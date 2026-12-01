"""rp.sync.detect steps the symbols through powers (2, 4, 8, 12, 16): the first with a spectral line says which
constellations are worth scoring. It only saves work: what is detected is what scoring them all detects"""
import numpy as np
import pytest

from rpps.sync import acquire as A

MODS = ["bpsk", "qpsk", "8psk", "16qam", "32qam", "16apsk", "32apsk"]

def symbols(rng, mod, n=4096, esn0=20.0, cfo=0.01):
    """Timed symbols of `mod`, `cfo` cycles a symbol off, in noise, unit rms"""
    pts = A.candidates([mod])[mod]
    y = pts[rng.integers(0, len(pts), n)]*np.exp(1j*(2*np.pi*cfo*np.arange(n) + 0.7))
    y = y + np.sqrt(10**(-esn0/10)/2)*(rng.standard_normal(n) + 1j*rng.standard_normal(n))
    return y/np.sqrt(np.mean(np.abs(y)**2))

@pytest.mark.parametrize("mod,power", [("bpsk", 2), ("qpsk", 4), ("8psk", 8), ("16qam", 4), ("32qam", 8),
                                       ("16apsk", 12), ("32apsk", 16)])
def test_the_first_power_with_a_line(rng, mod, power):
    assert A.first_line(symbols(rng, mod)) == power # (32QAM's 4th power line is too weak to count: |E s^4| 0.19)

def test_noise_and_short_blocks_show_no_line():
    for seed in range(50):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(4096) + 1j*rng.standard_normal(4096)
        assert A.first_line(z/np.sqrt(2)) is None, seed
    assert A.first_line(symbols(np.random.default_rng(0), "qpsk", n=100)) is None

@pytest.mark.parametrize("what", ["dc", "tone", "pattern"])
def test_a_line_in_the_symbols_themselves_says_nothing(rng, what):
    """A DC offset, a spur, a repeating idle pattern: their lines would show at every power"""
    y = symbols(rng, "8psk")
    n = np.arange(len(y))
    if what == "dc":
        y = y + 0.3
    elif what == "tone":
        y = y + 0.3*np.exp(2j*np.pi*0.123*n)
    else:
        y = np.tile(symbols(rng, "8psk", n=32, cfo=0.0), 128)
    assert A.first_line(y) is None

@pytest.mark.parametrize("power,kept", [(2, {"bpsk", "qpsk"}), (4, {"qpsk", "16qam", "32qam"}), (8, {"8psk", "16qam", "32qam"}),
                                        (12, {"16apsk", "32qam"}), (16, {"32apsk", "32qam"})])
def test_what_a_line_leaves_to_score(power, kept):
    cands = A.candidates(MODS)
    assert set(A.worth_scoring(cands, power)) == kept

def test_with_no_line_or_few_candidates_all_are_scored():
    cands = A.candidates(MODS)
    assert A.worth_scoring(cands, None) == cands
    two = A.candidates(["8psk", "16apsk"])
    assert A.worth_scoring(two, 2) == two # (none could make that line: nothing to go by)

@pytest.mark.parametrize("mod,esn0", [("bpsk", 8), ("qpsk", 10), ("8psk", 14), ("16qam", 16), ("16apsk", 18),
                                      ("32apsk", 20)])
def test_detect_scores_less_and_finds_the_same(rng, mod, esn0, monkeypatch):
    x = np.repeat(symbols(rng, mod, esn0=esn0, cfo=1e-3), 4).astype(np.complex64)
    fast = A.detect(x, 4.0, baud=1.0, betas=[0.35])
    monkeypatch.setattr(A, "first_line", lambda y: None)
    full = A.detect(x, 4.0, baud=1.0, betas=[0.35])
    assert fast.mod == full.mod
    assert 2 <= len(fast.scores) < len(full.scores) == len(MODS)
    assert all(fast.scores[n] == full.scores[n] for n in fast.scores)

@pytest.mark.parametrize("share", [0.1, 0.25, 0.4])
def test_a_part_of_the_symbols_in_a_simpler_modulation_rules_nothing_out(rng, share):
    """A burst's BPSK preamble before its payload: its line is real, and the payload's modulation still scored"""
    for mod in ("8psk", "16qam", "16apsk"):
        y = symbols(rng, mod)
        k = int(share*len(y))
        y[:k] = symbols(rng, "bpsk", n=k)
        assert mod in A.worth_scoring(A.candidates(MODS), A.first_line(y)), mod

@pytest.mark.parametrize("mod", ["32qam", "16qam", "16apsk"])
def test_a_line_just_short_of_counting_rules_no_one_out(mod):
    """32QAM's 8th power line (0.73) is missed now and then: its 12th must not rule it out"""
    for seed in range(20):
        y = symbols(np.random.default_rng(seed), mod, n=2048, esn0=18.0)
        assert mod in A.worth_scoring(A.candidates(MODS), A.first_line(y)), seed

@pytest.mark.parametrize("was,now,esn0", [("qpsk", "8psk", 12.0), ("qpsk", "16qam", 16.0), ("bpsk", "qpsk", 10.0),
                                          ("16apsk", "8psk", 18.0), ("8psk", "qpsk", 14.0)])
def test_a_lock_still_notices_the_modulation_changing(rng, was, now, esn0):
    """Lock.update rescores rivals: those the new block's line leaves possible, though the search scored them not"""
    def block(mod):
        return np.repeat(symbols(rng, mod, esn0=esn0, cfo=1e-3), 4).astype(np.complex64)
    lk = A.Lock.find(block(was), 4.0, baud=1.0, betas=[0.35], drop_db=100) # (the recheck alone: no Es/N0 drop)
    assert lk.det.mod == was and lk.update(block(was)).stale is None
    assert lk.update(block(now)).stale.startswith("looks like ")

def test_a_refined_lock_still_rechecks(rng):
    def block(mod):
        return np.repeat(symbols(rng, mod, esn0=14.0, cfo=1e-3), 4).astype(np.complex64)
    lk = A.Lock.find(block("qpsk"), 4.0, baud=1.0, betas=[0.35], drop_db=100)
    fine = lk.refine(block("qpsk"), baud=1.0)
    assert fine.update(block("qpsk")).stale is None
    assert fine.update(block("8psk")).stale.startswith("looks like 8psk")

def test_an_update_scores_nothing_more_while_the_cumulants_agree(rng, monkeypatch):
    x = np.repeat(symbols(rng, "16qam", esn0=18.0, cfo=1e-3), 4).astype(np.complex64)
    lk = A.Lock.find(x, 4.0, baud=1.0, betas=[0.35])
    scored = []
    monkeypatch.setattr(A, "score_all", lambda *a, **k: scored.append(1))
    assert lk.update(x).stale is None and not scored
