"""MetaX C500 smoke test for transactional shared-LoRA adaptation."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch
from torch import nn

from metattt.adaptation import (
    adapt_vla_jepa_phase_batch,
    build_vla_jepa_ttt_runtime,
)
from metattt.losses import phase_masked_jepa_l1_loss
from metattt.schemas import PhaseTokenBatch


class SharedPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(3, 4, bias=False)
        self.vj_predictor = nn.Linear(4, 1, bias=False)
        self.action_head = nn.Linear(4, 2, bias=False)
        self.register_buffer(
            "phase_inputs", torch.tensor([0.7, -0.2, 1.0]).repeat(1, 4, 1)
        )

    def forward(
        self,
        batch: PhaseTokenBatch,
        *,
        phase_token_mask=None,
        retrieval_weight=None,
    ):
        mask = batch.phase_token_mask if phase_token_mask is None else phase_token_mask
        prediction = self.vj_predictor(
            torch.tanh(self.shared(self.phase_inputs))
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
        return self.action_head(torch.tanh(self.shared(inputs)))


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("this smoke test requires the MetaX CUDA-compatible device")
    torch.manual_seed(11)
    device = torch.device("cuda:0")
    model = SharedPolicy().to(device)
    config = SimpleNamespace(
        metattt=SimpleNamespace(
            adaptation=SimpleNamespace(
                include_patterns=(r"^shared$",),
                rank=2,
                alpha=2,
                dropout=0.0,
                learning_rate=0.05,
                max_steps=3,
                max_grad_norm=1.0,
                weight_decay=0.0,
                drift_weight=1e-3,
            ),
            validation=SimpleNamespace(
                phase_split_strategy="uniform",
                held_out_fraction=0.25,
                min_phase_improvement=0.0,
                max_nonphase_degradation=0.02,
                max_action_drift=1.0,
                score_threshold=None,
                nonphase_penalty=1.0,
                action_penalty=0.0,
            ),
        )
    )
    runtime = build_vla_jepa_ttt_runtime(model, config)
    batch = PhaseTokenBatch(
        video=torch.zeros(1, 2, 10, 3, 2, 2, dtype=torch.uint8, device=device),
        phase_token_mask=torch.tensor([[1.0, 1.0, 1.0, 0.0]], device=device),
        retrieval_weight=torch.ones(1, device=device),
        lang=("grasp the cup",),
        video_id=("synthetic-contact",),
    )
    action_input = torch.tensor([[0.2, -0.4, 0.8]], device=device)
    with torch.no_grad():
        baseline_action = model.action(action_input).clone()
    frozen_before = model.action_head.weight.detach().clone()

    result = adapt_vla_jepa_phase_batch(
        runtime,
        model,
        batch,
        episode_id="c500-smoke",
        action_closure=lambda: model.action(action_input),
    )
    outcome = result.transaction
    if not outcome.committed or outcome.validation is None or outcome.step_summary is None:
        raise RuntimeError(f"C500 adaptation was not committed: {outcome}")
    torch.testing.assert_close(model.action_head.weight, frozen_before, rtol=0, atol=0)
    action_after = model.action(action_input).detach()
    if torch.equal(action_after, baseline_action):
        raise RuntimeError("shared LoRA update did not change the action path")

    payload = {
        "device": torch.cuda.get_device_name(0),
        "trainable": list(runtime.adapters.trainable_parameter_names()),
        "steps": len(outcome.step_summary.steps),
        "first_gradient_norm": outcome.step_summary.steps[0].gradient_norm,
        "held_out_phase_improvement": outcome.validation.phase_improvement,
        "nonphase_degradation": outcome.validation.nonphase_degradation,
        "action_drift": outcome.validation.action_drift,
        "train_mask": result.phase_split.train_mask.tolist(),
        "held_out_mask": result.phase_split.held_out_mask.tolist(),
        "nonphase_mask": result.nonphase_mask.tolist(),
        "committed": outcome.committed,
        "action_head_unchanged": True,
    }
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
