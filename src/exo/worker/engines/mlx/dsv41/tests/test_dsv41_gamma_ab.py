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


def test_default_policy_stays_inside_two_or_three(monkeypatch):
    """The owner's contract: 2 or 3 drafted tokens. Starts inside {2, 3} whatever the configured gamma, and never leaves it, whatever the acceptance history."""
    monkeypatch.delenv("EXO_DSV41_GAMMA_AB", raising=False)
    monkeypatch.delenv("EXO_DSV41_GAMMA_FIXED", raising=False)
    for configured, want in ((1, 2), (2, 2), (3, 3), (4, 3), (9, 3)):
        assert rounds._spec_policy(configured).next() == want, configured
    for n_acc in (0, 1, 2, 3, 4):          # the engine does not call update() today; the policy must hold if it is ever wired in
        p = rounds._spec_policy(3)
        seen = set()
        for _ in range(80):
            g = p.next()
            seen.add(g)
            p.update(g, min(n_acc, g))
        assert seen <= {2, 3}, (n_acc, seen)


def test_clamp_notes_itself_on_stderr_and_profiling_knobs_bypass_it(monkeypatch, capsys):
    monkeypatch.delenv("EXO_DSV41_GAMMA_AB", raising=False)
    monkeypatch.delenv("EXO_DSV41_GAMMA_FIXED", raising=False)
    rounds._spec_policy(3)
    assert capsys.readouterr().err == ""                       # the shipped default says nothing
    rounds._spec_policy(4)
    assert "outside the supported draft lengths" in capsys.readouterr().err
    monkeypatch.setenv("EXO_DSV41_GAMMA_FIXED", "4")           # explicit profiling pin is honoured unclamped
    assert rounds._spec_policy(3).next() == 4

