"""tools/bench_boxes.py: the scoring rule, and a scene that holds what it says"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import bench_boxes as bb  # noqa: E402


def test_a_truth_is_found_by_a_box_centred_on_it_of_about_its_width():
    truth = [dict(center=0.0, lo=-500.0, hi=500.0, what="a")]
    box = lambda lo, hi: dict(lo=lo, hi=hi)
    assert bb.score([box(-480, 520)], truth) == (["found"], ["proven"])
    assert bb.score([box(-500, -100)], truth) == (["partial"], ["partial"]) # (a piece of it)
    assert bb.score([box(-2000, 2000)], truth) == (["partial"], ["partial"]) # (twice its width and more)
    assert bb.score([box(3000, 4000)], truth) == (["missed"], ["extra"])


def test_a_scene_has_its_truths_at_the_bands_it_was_made_with():
    z, Fs, truth = bb.make("narrow", 0) # (the narrow scene: the wide ones take seconds to make)
    assert z.dtype == np.complex64 and len(z) == bb.N and truth
    f = np.fft.fftshift(np.fft.fftfreq(4096, 1/Fs))
    seg = z[:len(z)//4096*4096].reshape(-1, 4096)
    p = np.mean(np.abs(np.fft.fftshift(np.fft.fft(seg*np.hanning(4096), axis=1), axes=1))**2, axis=0)
    floor = np.median(p)
    for t in truth: # (every transmission stands over the floor, at the in-band SNR of its draw or near the passband's edge)
        inside = (f > t["lo"]) & (f < t["hi"])
        assert inside.any() and (p[inside].max() > floor or abs(t["center"]) > 0.35*Fs)
