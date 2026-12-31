from types import SimpleNamespace

import pytest
import torch
from torch import nn

from metattt.adaptation import (
    LoRALinear,
    adapt_vla_jepa_phase_batch,
    build_vla_jepa_ttt_runtime,
    prepare_vla_jepa_ttt_runtime,
)
from metattt.losses import phase_masked_jepa_l1_loss
from metattt.schemas import PhaseTokenBatch
from starVLA.training.metattt_deployment import MetaTTTDeployment


class ToyVLAJEPA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qwen_vl_interface = nn.Module()
        self.qwen_vl_interface.shared_q_proj = nn.Linear(3, 4, bias=False)
        self.vj_predictor = nn.Linear(4, 1, bias=False)
        self.action_model = nn.Linear(4, 2, bias=False)
        self.register_buffer(
            "phase_inputs", torch.tensor([0.7, -0.2, 1.0]).repeat(1, 4, 1)
        )

    def forward(self, batch, *, phase_token_mask=None, retrieval_weight=None):
        mask = batch.phase_token_mask if phase_token_mask is None else phase_token_mask
        prediction = self.vj_predictor(
            torch.tanh(self.qwen_vl_interface.shared_q_proj(self.phase_inputs))
        ).unsqueeze(2)
        target = torch.ones_like(prediction)
        loss = phase_masked_jepa_l1_loss(
            prediction,
            target,
            mask,
            retrieval_weight=retrieval_weight,
        ).loss
        return {"wm_loss": loss}

    def action(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(self.qwen_vl_interface.shared_q_proj(inputs))
        return self.action_model(hidden)


class FakeDistributedModel(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class FakeAccelerator:
    def __init__(self, distributed_type: str = "MULTI_GPU") -> None:
        self.distributed_type = SimpleNamespace(name=distributed_type)
        self.gradient_accumulation_steps = 1
        self._models = []
        self._optimizers = []
        self._schedulers = []
        self.backward_calls = 0
        self.clip_calls = 0
        self.prepare_args = None
        self.state = SimpleNamespace(deepspeed_plugin=None)

    def prepare(self, *args):
        self.prepare_args = args
        model, optimizer, *dataloaders = args
        wrapped = FakeDistributedModel(model)
        self._models.append(wrapped)
        self._optimizers.append(optimizer)
        return (wrapped, optimizer, *dataloaders)

    def unwrap_model(self, model):
        return model.module

    def backward(self, loss):
        self.backward_calls += 1
        loss.backward()

    def clip_grad_norm_(self, parameters, max_norm):
        self.clip_calls += 1
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)


class FakeDeepSpeedEngine(FakeDistributedModel):
    def __init__(self, module: nn.Module, optimizer) -> None:
        super().__init__(module)
        self.optimizer = optimizer
        self.lr_scheduler = None
        self.backward_calls = 0
        self.step_calls = 0
        self._partitioned_grads = {}
        self._partitioned_norm = torch.tensor(0.0)
        self.optimizer.scaled_global_norm = lambda: self._partitioned_norm

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    def backward(self, loss):
        self.backward_calls += 1
        loss.backward()
        self._partitioned_grads = {
            parameter: parameter.grad.detach().clone()
            for group in self.optimizer.param_groups
            for parameter in group["params"]
            if parameter.grad is not None
        }
        self._partitioned_norm = torch.stack(
            [gradient.float().square().sum() for gradient in self._partitioned_grads.values()]
        ).sum().sqrt()
        for parameter in self._partitioned_grads:
            parameter.grad = None

    def step(self):
        self.step_calls += 1
        for parameter, gradient in self._partitioned_grads.items():
            parameter.grad = gradient
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._partitioned_grads = {}


class FakeDeepSpeedAccelerator(FakeAccelerator):
    def __init__(self, stage: int = 2) -> None:
        super().__init__("DEEPSPEED")
        self.state = SimpleNamespace(
            deepspeed_plugin=SimpleNamespace(
                deepspeed_config={
                    "train_micro_batch_size_per_gpu": "auto",
                    "zero_optimization": {"stage": stage},
                }
            )
        )

    def prepare(self, *args):
        self.prepare_args = args
        model, optimizer, *dataloaders = args
        engine = FakeDeepSpeedEngine(model, optimizer)
        self._models.append(engine)
        self._optimizers.append(optimizer)
        return (engine, optimizer, *dataloaders)


def _config():
    return SimpleNamespace(
        metattt=SimpleNamespace(
            adaptation=SimpleNamespace(
                include_patterns=(r"^qwen_vl_interface\.shared_q_proj$",),
                rank=2,
                alpha=4,
                dropout=0.0,
                learning_rate=0.05,
                max_steps=2,
                max_grad_norm=0.5,
                weight_decay=0.0,
                drift_weight=0.01,
            ),
            validation=SimpleNamespace(
                held_out_fraction=0.34,
                phase_split_strategy="tail",
                min_train_positions=1,
                min_validation_positions=1,
                min_phase_improvement=0.0,
                max_nonphase_degradation=1.0,
                max_action_drift=1.0,
                score_threshold=None,
                nonphase_penalty=0.0,
                action_penalty=0.0,
            ),
        )
    )


def _batch():
    return PhaseTokenBatch(
        video=torch.zeros(1, 2, 8, 3, 2, 2, dtype=torch.uint8),
        phase_token_mask=torch.tensor([[1.0, 1.0, 1.0, 0.0]]),
        retrieval_weight=torch.ones(1),
        lang=("grasp the cup",),
        video_id=("cup-contact",),
    )


def test_accelerate_lifecycle_prepares_only_ttt_optimizer_and_no_scheduler() -> None:
    torch.manual_seed(7)
    model = ToyVLAJEPA()
    runtime = build_vla_jepa_ttt_runtime(model, _config())
    original_state = runtime.state
    accelerator = FakeAccelerator()
    phase_loader = object()

    prepared = prepare_vla_jepa_ttt_runtime(
        accelerator, model, runtime, phase_loader
    )

    assert isinstance(model.qwen_vl_interface.shared_q_proj, LoRALinear)
    assert accelerator.prepare_args == (model, runtime.optimizer, phase_loader)
    assert prepared.raw_model is model
    assert prepared.dataloaders == (phase_loader,)
    assert prepared.runtime.state is not original_state
    assert prepared.runtime.state.optimizer is prepared.runtime.optimizer
    assert len(accelerator.prepare_args) == 3

    action_input = torch.tensor([[0.2, -0.4, 0.8]])
    result = adapt_vla_jepa_phase_batch(
        prepared.runtime,
        prepared.model,
        _batch(),
        episode_id="accelerate-contact",
        action_closure=lambda: model.action(action_input),
    )
    assert result.transaction.committed
    assert accelerator.backward_calls == 2
    assert accelerator.clip_calls == 2


def test_deepspeed_zero2_uses_separate_backward_and_engine_step() -> None:
    torch.manual_seed(9)
    model = ToyVLAJEPA()
    runtime = build_vla_jepa_ttt_runtime(model, _config())
    accelerator = FakeDeepSpeedAccelerator(stage=2)

    prepared = prepare_vla_jepa_ttt_runtime(
        accelerator, model, runtime, object()
    )
    engine = prepared.model
    assert isinstance(engine, FakeDeepSpeedEngine)
    assert engine.lr_scheduler is None
    assert (
        accelerator.state.deepspeed_plugin.deepspeed_config["gradient_clipping"]
        == pytest.approx(runtime.optimizer_config.max_grad_norm)
    )

    action_input = torch.tensor([[0.2, -0.4, 0.8]])
    result = adapt_vla_jepa_phase_batch(
        prepared.runtime,
        engine,
        _batch(),
        episode_id="deepspeed-contact",
        action_closure=lambda: model.action(action_input),
    )
    assert result.transaction.committed
    assert engine.backward_calls == 2
    assert engine.step_calls == 2


def test_deepspeed_zero3_is_rejected_before_prepare() -> None:
    model = ToyVLAJEPA()
    runtime = build_vla_jepa_ttt_runtime(model, _config())
    accelerator = FakeDeepSpeedAccelerator(stage=3)

    with pytest.raises(ValueError, match="ZeRO stages 0-2"):
        prepare_vla_jepa_ttt_runtime(accelerator, model, runtime, object())
    assert accelerator.prepare_args is None


def test_deepspeed_auto_batch_requires_phase_dataloader() -> None:
    model = ToyVLAJEPA()
    runtime = build_vla_jepa_ttt_runtime(model, _config())

    with pytest.raises(ValueError, match="requires a phase dataloader"):
        prepare_vla_jepa_ttt_runtime(
            FakeDeepSpeedAccelerator(), model, runtime
        )


def test_runtime_refuses_offline_prepared_accelerator_and_accumulation() -> None:
    model = ToyVLAJEPA()
    runtime = build_vla_jepa_ttt_runtime(model, _config())
    used = FakeAccelerator()
    used._optimizers.append(object())
    with pytest.raises(ValueError, match="fresh dedicated Accelerator"):
        prepare_vla_jepa_ttt_runtime(used, model, runtime, object())

    accumulating = FakeAccelerator()
    accumulating.gradient_accumulation_steps = 2
    with pytest.raises(ValueError, match="gradient_accumulation_steps=1"):
        prepare_vla_jepa_ttt_runtime(
            accumulating, model, runtime, object()
        )


def test_starvla_deployment_entry_adapts_and_resets_episode() -> None:
    torch.manual_seed(13)
    model = ToyVLAJEPA()
    deployment = MetaTTTDeployment.prepare(
        model=model,
        config=_config(),
        accelerator=FakeAccelerator(),
        phase_dataloader=object(),
    )
    baseline = {
        name: value.clone()
        for name, value in deployment.prepared.runtime.adapters.adapter_state_dict().items()
    }
    action_input = torch.tensor([[0.2, -0.4, 0.8]])

    result = deployment.adapt_on_phase_tokens(
        _batch(),
        episode_id="deployment-contact",
        action_closure=lambda: model.action(action_input),
    )
    assert result.transaction.committed
    assert any(
        not torch.equal(value, baseline[name])
        for name, value in deployment.prepared.runtime.adapters.adapter_state_dict().items()
    )

    deployment.reset_episode("deployment-contact")
    restored = deployment.prepared.runtime.adapters.adapter_state_dict()
    for name, value in baseline.items():
        torch.testing.assert_close(restored[name], value, rtol=0, atol=0)
