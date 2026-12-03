"""The parallel runner on DVB-S2 gives the serial runner's output"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError
from rpps.parallel import Frame
from support.gpu import needs_gpu
from support.parallel import FRAMES, receive

# ---- the parallel runner on DVB-S2: the same output as the serial runner

@pytest.mark.parametrize("ex,kw", [("inline", {}), ("thread", {"workers": 4}), ("thread", {"workers": 3, "max_batch": 1}),
                                   ("process", {"workers": 2}), ("process", {"workers": 3, "max_batch": 2})])
def test_same_output_as_the_serial_runner(s2, ex, kw):
    p, x, o, data, dfl = s2
    want, _ = receive(p.rx(), x, o)
    rx = p.rx(parallel=rp.parallel.Parallel(ex, **kw))
    got, st = receive(rx, x, o)
    rx.close()
    assert np.array_equal(got, want) and np.array_equal(got, data)
    assert st.est["parallel"]["frames"] == len(FRAMES)
    assert st.est["dvbs2_bb"]["crc_failed"] == 0 if "dvbs2_bb" in st.est else True

def test_any_block_cut(s2):
    p, x, o, data, dfl = s2
    rx = p.rx(parallel=rp.parallel.Parallel("thread", workers=2))
    got, _ = receive(rx, x, o, cuts=[30011]*(len(x)//30011) + [len(x) % 30011])
    rx.close()
    assert np.array_equal(got, data)

def test_noise_and_failed_frames_match_the_serial_runner(s2):
    """At low SNR some frames fail to decode: the same ones, in the same place, as in the serial runner"""
    p, x, o, data, dfl = s2
    want, _ = receive(p.rx(), x, o, noise=0.5)
    rx = p.rx(parallel=rp.parallel.Parallel("thread", workers=2))
    got, _ = receive(rx, x, o, noise=0.5)
    rx.close()
    assert np.array_equal(got, want)

def test_frame_cut_short_is_reported_and_the_next_frames_decode(s2):
    p, x, o, data, dfl = s2
    cut = 4*5000
    y = np.concatenate((x[:cut], x[cut + 8:]))
    want, _ = receive(p.rx(), y, o)
    rx = p.rx(parallel=rp.parallel.Parallel("inline"))
    got, st = receive(rx, y, o)
    assert np.array_equal(got, want) and np.array_equal(got, data[dfl[0]:])
    assert any(r["what"] == "cut short" for r in st.control.reports)

@needs_gpu
def test_on_a_gpu_the_output_is_the_serial_runners(s2):
    """The region with the GPU: noisy frames, some failing, come out as the serial runner gives them"""
    p, x, o, data, dfl = s2
    want, _ = receive(p.rx(), x, o, noise=0.5)
    rx = p.rx(parallel=rp.parallel.Parallel("thread", workers=2, device=True))
    got, _ = receive(rx, x, o, noise=0.5)
    rx.close()
    assert np.array_equal(got, want)

def test_a_profile_without_a_region_refuses_parallel():
    with pytest.raises(ConfigError, match="no parallel region"):
        rp.profile.load("dvbs/qpsk_3_4").rx(parallel=rp.parallel.Parallel())
