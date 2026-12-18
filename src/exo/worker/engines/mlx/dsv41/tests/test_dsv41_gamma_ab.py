"""EXO_DSV41_GAMMA_AB / EXO_DSV41_GAMMA_FIXED: profiling policies for the draft length (default adaptive policy unchanged)."""
from exo.worker.engines.mlx.dsv41 import rounds


def test_default_is_the_adaptive_policy(monkeypatch):
    monkeypatch.delenv("EXO_DSV41_GAMMA_AB", raising=False)
    monkeypatch.delenv("EXO_DSV41_GAMMA_FIXED", raising=False)
    p = rounds._spec_policy(3)
    assert type(p).__name__ == "GammaPolicy"
    assert p.next() == 3


def test_fixed_pins_the_draft_length(monkeypatch):
    monkeypatch.delenv("EXO_DSV41_GAMMA_AB", raising=False)
    monkeypatch.setenv("EXO_DSV41_GAMMA_FIXED", "4")
    p = rounds._spec_policy(3)
    assert [p.next() for _ in range(12)] == [4] * 12


def test_ab_rotates_in_blocks(monkeypatch):
    monkeypatch.setenv("EXO_DSV41_GAMMA_AB", "3,4:5")
    p = rounds._spec_policy(3)
    seq = [p.next() for _ in range(20)]
    assert seq == [3] * 5 + [4] * 5 + [3] * 5 + [4] * 5
    p.update(3, 2)           # the engine never calls update today; the wrapper must tolerate it
