"""Single-process C500 smoke test for the real Accelerate TTT lifecycle."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch
from accelerate import Accelerator
from torch import nn
from torch.utils.data import DataLoader

from metattt.losses import phase_masked_jepa_l1_loss
from metattt.schemas import PhaseTokenBatch
from starVLA.training.metattt_deployment import MetaTTTDeployment


class SmokeVLAJEPA(nn.Module):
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
        return {
            "wm_loss": phase_masked_jepa_l1_loss(
                prediction,
                target,
                mask,
                retrieval_weight=retrieval_weight,
            ).loss
        }

    def action(self, inputs):
        hidden = torch.tanh(self.qwen_vl_interface.shared_q_proj(inputs))
        return self.action_model(hidden)


def config():
    return SimpleNamespace(
        metattt=SimpleNamespace(
            adaptation=SimpleNamespace(
                include_patterns=(r"^qwen_vl_interface\.shared_q_proj$",),
                rank=2,
                alpha=4,
                dropout=0.0,
                learning_rate=0.05,
                max_steps=3,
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


def main() -> None:
    torch.manual_seed(17)
    accelerator = Accelerator(gradient_accumulation_steps=1)
    model = SmokeVLAJEPA()
    action_head_before = model.action_model.weight.detach().clone()
    deployment = MetaTTTDeployment.prepare(
        model=model,
        config=config(),
        accelerator=accelerator,
        phase_dataloader=DataLoader([0], batch_size=1),
    )
    device = accelerator.device
    batch = PhaseTokenBatch(
        video=torch.zeros(1, 2, 8, 3, 2, 2, dtype=torch.uint8, device=device),
        phase_token_mask=torch.tensor(
            [[1.0, 1.0, 1.0, 0.0]], device=device
        ),
        retrieval_weight=torch.ones(1, device=device),
        lang=("grasp the cup",),
        video_id=("cup-contact",),
    )
    action_input = torch.tensor([[0.2, -0.4, 0.8]], device=device)
    action_before = model.action(action_input).detach().clone()

    result = deployment.adapt_on_phase_tokens(
        batch,
        episode_id="accelerate-c500-contact",
        action_closure=lambda: model.action(action_input),
    )
    action_after = model.action(action_input).detach()
    output = {
        "device": str(device),
        "distributed_type": deployment.prepared.distributed_type,
        "committed": result.transaction.committed,
        "steps": len(result.transaction.step_summary.steps),
        "action_changed": not torch.equal(action_after, action_before),
        "action_head_unchanged": torch.equal(
            model.action_model.weight.detach().cpu(), action_head_before.cpu()
        ),
        "held_out_improvement": result.transaction.validation.phase_improvement,
    }
    print(json.dumps(output, indent=2))

    assert output["committed"]
    assert output["steps"] == 3
    assert output["action_changed"]
    assert output["action_head_unchanged"]


if __name__ == "__main__":
    main()
