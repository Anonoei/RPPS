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

@pytest.mark.parametrize("block,cuts", [(4096, None), (7919, [100_000])])
def test_a_long_call_cut_by_the_runner_gives_the_same(s2, block, cuts):
    """`Parallel(block=)`: the front takes a long call a block at a time"""
    p, x, o, data, dfl = s2
    rx = p.rx(parallel=rp.parallel.Parallel("thread", workers=2, block=block))
    if cuts: # (calls of several blocks, the last a remainder)
        cuts = cuts*(len(x)//cuts[0]) + [len(x) % cuts[0]]
    got, st = receive(rx, x, o, cuts=cuts) if cuts else receive(rx, x, o)
    rx.close()
    assert np.array_equal(got, data) and st.est["parallel"]["frames"] == len(FRAMES)

@pytest.mark.parametrize("block", [4096, 7919, 65536])
def test_the_fronts_first_stages_run_ahead_with_the_same_output(s2, block):
    """Noisy, in calls of several blocks: what the stages ahead on their own thread give is what one thread gives"""
    p, x, o, data, dfl = s2
    outs, states = [], []
    for ahead in (None, 0):
        rx = p.rx(parallel=rp.parallel.Parallel("thread", workers=2, block=block))
        if ahead is None:
            assert [s.step.id for s in rx.slots[:rx.ahead]] == ["timing", "inversion", "carrier"]
        else:
            rx.ahead = ahead
        got, st = receive(rx, x, o, cuts=[150_000]*(len(x)//150_000) + [len(x) % 150_000], noise=0.5)
        rx.close()
        outs.append(got)
        states.append(([(e["step"], e["fields"], e["at"]) for e in st.control.log], [m.sample for m in rx.take_messages()]))
    assert np.array_equal(*outs) and states[0] == states[1]

def test_noise_and_failed_frames_match_the_serial_runner(s2):
    """At low SNR some frames fail to decode: the same ones, in the same place, as in the serial runner"""
    p, x, o, data, dfl = s2
    want, _ = receive(p.rx(), x, o, noise=0.5)
    rx = p.rx(parallel=rp.parallel.Parallel("thread", workers=2))
    got, _ = receive(rx, x, o, noise=0.5)
    rx.close()
    assert np.array_equal(got, want)

def test_output_starts_where_the_serial_runners_does_when_the_stream_starts_late(s2):
    """A stream that begins at sample 100000 (a seek): the first output item sits at the serial runner's position, not at 0"""
    p, x, o, data, dfl = s2
    starts = []
    for rx in (p.rx(), p.rx(parallel=rp.parallel.Parallel("inline"))):
        st, firsts = None, []
        for k, c in enumerate(np.array_split(x, 4)):
            d = rp.Data(c, Fs=o.Fs, sps=4, delay=o.delay, stream=st, flush=k == 3)
            if st is None:
                d.meta.stream.pos = d.meta.pos = 100_000
            st = d.stream
            y = rx(d)
            if len(y):
                firsts.append(y.meta.pos)
        starts.append(firsts[0])
    assert starts[0] > 0 and starts[1] == starts[0]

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
    rx = p.rx(parallel=rp.parallel.Parallel("thread", workers=2, gpu=True))
    got, _ = receive(rx, x, o, noise=0.5)
    rx.close()
    assert np.array_equal(got, want)

def test_a_profile_without_a_region_refuses_parallel():
    with pytest.raises(ConfigError, match="no parallel region"):
        rp.profile.load("dvbs/qpsk_3_4").rx(parallel=rp.parallel.Parallel())

def test_a_cut_call_reports_its_frames(s2):
    """p.rx(progress=) over a parallel runner, its front's first stages on their own thread: every frame is said, and
    still handed out"""
    p, x, o, data, dfl = s2
    seen = []
    rx = p.rx(progress=seen.append, parallel=rp.parallel.Parallel("thread", workers=2, block=4096))
    got, _ = receive(rx, x, o)
    messages = rx.take_messages()
    rx.close()
    assert np.array_equal(got, data) and len(messages) == 2*len(FRAMES)
    assert sorted(e.message.sample for e in seen if e.kind == "found") == [m.sample for m in messages]

@pytest.mark.parametrize("ex,kw", [("inline", {}), ("thread", {"workers": 2}), ("process", {"workers": 2})])
def test_the_messages_are_the_serial_runners(s2, ex, kw):
    """The same kinds, fields, payloads, frames and places, so kinds= and capture rules work with parallel= too"""
    p, x, o, data, dfl = s2
    said = []
    for par in (None, rp.parallel.Parallel(ex, **kw)):
        for kinds in (None, ["bbheader"]):
            rx = p.rx(parallel=par, kinds=kinds)
            receive(rx, x, o)
            said.append([(m.kind, m.fields, m.payload, m.bits, m.crc_ok, m.check, m.sample, m.frame, m.parts)
                         for m in rx.take_messages()])
            if par is not None:
                rx.close()
    assert said[0] == said[2] and said[1] == said[3] and [m[0] for m in said[3]] == ["bbheader"]*len(FRAMES)
