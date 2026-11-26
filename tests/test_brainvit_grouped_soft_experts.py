from __future__ import annotations

from collections import OrderedDict

import torch

from bha.models.retrieval.group_moe import (
    BrainViTLatentMoEExpertEncoder,
    GroupedSoftResidualExpertBank,
)


def make_bank(*, gate_init: float = 0.0, epsilon: float = 0.02):
    return GroupedSoftResidualExpertBank(
        OrderedDict(openclip=16, dinov2l=12, mae=10, dfn=8),
        input_dim=20,
        num_experts=4,
        expert_rank=6,
        router_hidden_dim=7,
        router_epsilon=epsilon,
        residual_gate_init=gate_init,
        residual_dropout=0.0,
    )


def test_zero_gated_group_bank_exactly_replays_anchors() -> None:
    torch.manual_seed(1)
    bank = make_bank(gate_init=0.0)
    brain = torch.randn(5, 20)
    anchors = {
        name: torch.randn(5, output_dim)
        for name, output_dim in bank.expert_dims.items()
    }
    outputs, routing = bank(brain, anchors)
    for name in bank.group_names:
        assert torch.equal(outputs[name], anchors[name])
    assert torch.equal(
        routing["weights"].sum(dim=-1),
        torch.ones_like(routing["weights"].sum(dim=-1)),
    )


def test_group_weights_are_normalized_and_have_epsilon_floor() -> None:
    torch.manual_seed(2)
    bank = make_bank(gate_init=0.01, epsilon=0.04)
    with torch.no_grad():
        bank.group_routers["openclip"].bias.copy_(
            torch.tensor((10.0, -10.0, -10.0, -10.0))
        )
    routing = bank.route(torch.randn(9, 20))
    weights = routing["weights"]
    assert weights.shape == (9, 4, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(9, 4), atol=1e-6)
    assert float(weights.min()) >= 0.04 / 4 - 1e-7


def test_group_routers_are_independent() -> None:
    bank = make_bank(gate_init=0.01)
    with torch.no_grad():
        bank.group_routers["openclip"].bias.copy_(torch.tensor((4.0, 0.0, 0.0, 0.0)))
        bank.group_routers["dinov2l"].bias.copy_(torch.tensor((0.0, 4.0, 0.0, 0.0)))
    weights = bank.route(torch.zeros(3, 20))["weights"]
    assert torch.equal(weights[:, 0].argmax(dim=-1), torch.zeros(3, dtype=torch.long))
    assert torch.equal(weights[:, 1].argmax(dim=-1), torch.ones(3, dtype=torch.long))


def test_group_router_and_residuals_receive_gradients() -> None:
    torch.manual_seed(3)
    bank = make_bank(gate_init=0.01)
    brain = torch.randn(7, 20)
    anchors = {
        name: torch.randn(7, output_dim)
        for name, output_dim in bank.expert_dims.items()
    }
    outputs, _ = bank(brain, anchors)
    loss = sum(output.square().mean() for output in outputs.values())
    loss.backward()
    assert any(
        parameter.grad is not None and bool(torch.any(parameter.grad != 0))
        for parameter in bank.group_routers.parameters()
    )
    assert any(
        parameter.grad is not None and bool(torch.any(parameter.grad != 0))
        for parameter in bank.residuals.parameters()
    )


def test_expert_encoder_uses_configured_expert_bank() -> None:
    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = {"openclip": lambda brain: brain - 100.0}

        @staticmethod
        def forward_brain(eeg, subject_ids):
            return eeg

        @staticmethod
        def forward_retrieval_brain(brain):
            return brain

        @staticmethod
        def forward_experts(brain):
            return {"openclip": brain + 7.0}

    encoder = BrainViTLatentMoEExpertEncoder(FakeModel(), "openclip")
    actual = encoder(torch.zeros(2, 3))
    assert torch.equal(actual, torch.full((2, 3), 7.0))


if __name__ == "__main__":
    tests = (
        test_zero_gated_group_bank_exactly_replays_anchors,
        test_group_weights_are_normalized_and_have_epsilon_floor,
        test_group_routers_are_independent,
        test_group_router_and_residuals_receive_gradients,
        test_expert_encoder_uses_configured_expert_bank,
    )
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
