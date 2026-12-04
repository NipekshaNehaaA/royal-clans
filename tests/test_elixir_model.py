"""Unit tests for M3 ElixirModel."""

from __future__ import annotations

import pytest

from callout.core.elixir_model import ElixirModel


def test_elixir_regen_rates() -> None:
    m1 = ElixirModel(initial_elixir=2.0, fusion_k=0.35, multiplier=1, now=0.0)
    assert m1.update(now=2.8) == pytest.approx(3.0)

    m2 = ElixirModel(initial_elixir=2.0, fusion_k=0.35, multiplier=2, now=0.0)
    assert m2.update(now=1.4) == pytest.approx(3.0)

    m3 = ElixirModel(initial_elixir=2.0, fusion_k=0.35, multiplier=3, now=0.0)
    assert m3.update(now=0.93) == pytest.approx(3.0)


def test_elixir_spend_and_vision_fusion() -> None:
    m = ElixirModel(initial_elixir=6.0, fusion_k=0.5, multiplier=1, now=0.0)
    assert m.spend(4.0) == pytest.approx(2.0)
    # After 0s, clock=2.0, vision=4.0 with conf=1.0 -> 2.0 + 0.5*(4.0 - 2.0) = 3.0
    assert m.update(vision_elixir=4.0, vision_confidence=1.0, now=0.0) == pytest.approx(3.0)
