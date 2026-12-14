"""rpps.sync.SpreadSync: chips aligned to a spreading code's symbols"""
import numpy as np
import pytest

import rpps as rp


def chips(rng, lead, symbols=1000, esn0_db=None):
    """Barker-11 chips carrying random quarter turns, `lead` chips of nothing before"""
    code = rp.sequence.load("barker11")
    s = np.exp(0.5j*np.pi*rng.integers(0, 4, symbols))
    x = np.concatenate((np.zeros(lead), (s[:, None]*code.waveforms[0]).ravel())).astype(np.complex64)
    if esn0_db is not None:
        var = 10**(-esn0_db/10)
        x = x + np.sqrt(var/2)*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64), s


def run(x, block, **kw):
    op, stream, out = rp.sync.SpreadSync("barker11", **kw), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=11e6, sps=1, stream=stream, flush=i + block >= len(x))
        stream = d.stream
        out.append(np.asarray((d + op).data))
    return np.concatenate(out), stream.est["spread_sync"]


@pytest.mark.parametrize("lead", [0, 1, 5, 10, 27])
def test_the_output_starts_a_symbol_every_code_period(rng, lead):
    x, s = chips(rng, lead, esn0_db=5.0)
    y, est = run(x, len(x))
    assert est["offset"] == lead % 11
    got = y[:len(y)//11*11].reshape(-1, 11) @ rp.sequence.load("barker11").waveforms[0]/11
    k = (lead + 5)//11 # (whole symbols of nothing first: the chips are moved the short way round)
    n = min(len(got) - k, len(s))
    assert len(y) == len(x) and n >= len(s) - 1 and np.mean(np.abs(got[k:k + n] - s[:n]) < 0.7) > 0.99


@pytest.mark.parametrize("block", [1, 703, 4096])
def test_it_does_not_matter_how_the_stream_is_cut(rng, block):
    x, _ = chips(rng, 7, symbols=300, esn0_db=5.0)
    whole, _ = run(x, len(x))
    np.testing.assert_array_equal(run(x, block)[0], whole)


def test_another_offset_is_picked_up_and_noise_moves_nothing(rng):
    a, _ = chips(rng, 3, symbols=640)
    b, _ = chips(rng, 8, symbols=640)
    quiet = (0.1*(rng.standard_normal(11*640) + 1j*rng.standard_normal(11*640))).astype(np.complex64)
    y, est = run(np.concatenate((a[:3 + 11*640], quiet)), 4096)
    assert est["offset"] == 3 and est["moves"] == 0
    y, est = run(np.concatenate((a[:3 + 11*640], b)), 4096)
    assert est["moves"] == 1


SHR = [0]*8 + [7, 10]

def oqpsk_frames(rng, leads, data=30, noise=0.0):
    """802.15.4 frames as complex chip pairs (even chip on I, odd on Q): an SHR and `data` symbols each, `leads[i]` chips of
    nothing before frame i. -> chips, [each frame's symbols]"""
    w = rp.sequence.load("ieee802154_2450").waveforms
    pairs = (w[:, 0::2] + 1j*w[:, 1::2]).astype(np.complex64)
    parts, sent = [], []
    for lead in leads:
        s = SHR + [int(v) for v in rng.integers(0, 16, data)]
        parts += [np.zeros(lead, np.complex64), np.concatenate([pairs[i] for i in s])]
        sent.append(s)
    x = np.concatenate(parts + [np.zeros(48, np.complex64)]) # (quiet after: a symbol read a slot late is whole)
    if noise:
        x = x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x))).astype(np.complex64)
    return x.astype(np.complex64), sent, pairs

def read_symbols(y, pairs):
    """The waveform each whole symbol of y despreads strongest to, from the start"""
    n = len(y)//16
    return np.argmax(np.abs(y[:n*16].reshape(n, 16) @ np.conj(pairs).T), axis=1)

def frames_read(got, sent):
    """How many of the frames' symbols (SHR and data) are found whole in `got`, in order"""
    got, found = list(got), 0
    for s in sent:
        for a in range(len(got) - len(s) + 1):
            if got[a:a + len(s)] == s:
                found += 1
                break
    return found

def test_a_locked_stream_reads_each_frame_at_its_own_offset(rng):
    """Frames close together, each at an offset of its own (802.15.4's codes are shifts of each other: a window gives
    one offset to all of those in it)"""
    x, sent, pairs = oqpsk_frames(rng, [3, 57, 105, 89, 150, 133], noise=0.05)
    def read(**kw):
        op, stream = rp.sync.SpreadSync("ieee802154_2450", pair=True, **kw), None
        d = rp.Data(x, Fs=1e6, sps=1, flush=True)
        return read_symbols(np.asarray((d + op).data), pairs)
    assert frames_read(read(lock=SHR), sent) == len(sent)
    assert frames_read(read(), sent) < len(sent)

@pytest.mark.parametrize("block", [1, 701, 4096])
def test_a_locked_stream_does_not_depend_on_how_it_is_cut(rng, block):
    x, _, _ = oqpsk_frames(rng, [3, 57, 105, 89], noise=0.05)
    def run_locked(step):
        op, stream, out = rp.sync.SpreadSync("ieee802154_2450", pair=True, lock=SHR), None, []
        for i in range(0, len(x), step):
            d = rp.Data(x[i:i + step], Fs=1e6, sps=1, stream=stream, flush=i + step >= len(x))
            stream = d.stream
            out.append(np.asarray((d + op).data))
        return np.concatenate(out), stream.est["spread_sync"]
    whole, e = run_locked(len(x))
    cut, f = run_locked(block)
    np.testing.assert_array_equal(cut, whole)
    assert (e["offset"], e["moves"]) == (f["offset"], f["moves"]) and len(whole) == len(x)

def test_noise_alone_is_no_frame(rng):
    n = (0.2*(rng.standard_normal(20000) + 1j*rng.standard_normal(20000))).astype(np.complex64)
    op = rp.sync.SpreadSync("ieee802154_2450", pair=True, lock=SHR)
    d = rp.Data(n, Fs=1e6, sps=1, flush=True)
    d + op
    assert d.stream.est["spread_sync"]["moves"] == 0 and d.stream.est["spread_sync"]["offset"] == 0

def test_a_lock_needs_a_word_of_the_code_and_not_a_hold():
    with pytest.raises(ValueError, match="lock"):
        rp.sync.SpreadSync("ieee802154_2450", pair=True, lock=[0, 99])
    with pytest.raises(ValueError, match="lock"):
        rp.sync.SpreadSync("ieee802154_2450", pair=True, lock=SHR, hold=2)

def test_a_locked_frame_is_turned_back_by_the_carrier_its_word_read(rng):
    """Each frame at a phase and frequency of its own (a staggered signal has no carrier loop: the word is all there is)"""
    x, sent, pairs = oqpsk_frames(rng, [3, 57, 105, 89, 150, 133], noise=0.05)
    n = np.arange(len(x))
    turned = (x*np.exp(1j*(0.9 + 0.01*n))).astype(np.complex64) # (0.01 rad a chip: 1.6 kHz at 1 MChip/s pairs)
    def read(y, **kw):
        d = rp.Data(y, Fs=1e6, sps=1, flush=True)
        return read_symbols(np.asarray((d + rp.sync.SpreadSync("ieee802154_2450", pair=True, **kw)).data), pairs)
    assert frames_read(read(turned, lock=SHR), sent) == len(sent)
    assert frames_read(read(turned), sent) < len(sent)
