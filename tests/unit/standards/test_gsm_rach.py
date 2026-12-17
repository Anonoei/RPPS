"""GSM's random access burst (gsm/rach) against a mobile written here from 3GPP TS 45.002 5.2.7 and 45.003 4.6.1: parity and
colour bits, convolutional code, burst layout, and the downlink test's GMSK; no capture has been decoded"""
import numpy as np
import pytest

import rpps as rp
from support.gsm import FS, SPS, conv, modulate, parity

# TS 45.002 Table 5.2.7-2 and 5.2.7-3 (TS0)
TAIL = "00111010"
TRAIN = "01001011011111111001100110101010001111000"

def burst(ra, ncc, bcc):
    d = [ra >> k & 1 for k in range(8)]
    bsic = [(8*ncc + bcc) >> (5 - k) & 1 for k in range(6)]
    colour = [p ^ b for p, b in zip(parity(d, [5, 3, 2, 1, 0], 6), bsic)]
    return [int(c) for c in TAIL + TRAIN] + conv(d + colour + [0]*4) + [0, 0, 0]

def capture(requests, ncc, bcc, snr=18.0, cfo=900.0):
    rng = np.random.default_rng(len(requests))
    out = []
    for ra in requests:
        x = modulate([[burst(ra, ncc, bcc) + [1]*60] + [None]*7])[:1250*SPS]
        on = np.zeros(len(x))
        on[:88*SPS] = 1
        ramp = 0.5 - 0.5*np.cos(np.pi*np.arange(2*SPS)/(2*SPS))
        on[88*SPS:90*SPS] = ramp[::-1]
        lead = np.zeros(2400 + 2*SPS)
        y = np.concatenate((lead[:-2*SPS], x[:2*SPS]*ramp, x*on, np.zeros(1500)))
        out.append(y)
    x = np.concatenate(out + [np.zeros(3000)])
    x = x*np.exp(2j*np.pi*cfo*np.arange(len(x))/FS)
    noise = rng.normal(size=len(x)) + 1j*rng.normal(size=len(x))
    return (x + noise*np.sqrt(0.5*SPS*10**(-snr/10))).astype(np.complex64)

def test_sequences():
    bits = lambda name: "".join(str(int(b)) for b in rp.sequence.load(name).bits)
    assert bits("gsm_rach") == TRAIN and bits("gsm_rach_tail") == TAIL

@pytest.mark.parametrize("ncc,bcc", [(0, 0), (2, 5), (7, 3)])
def test_channel_requests(ncc, bcc):
    asked = [0x03, 0xE7, 0x5A, 0x91, 0x00, 0xFF]
    msgs = rp.profile.Decoder("gsm/rach", Fs=FS, ncc=ncc, bcc=bcc).feed(capture(asked, ncc, bcc), flush=True)
    assert [m.fields["ra"] for m in msgs if m.crc_ok] == asked

def test_a_request_to_another_cell_fails():
    msgs = rp.profile.Decoder("gsm/rach", Fs=FS, ncc=2, bcc=4).feed(capture([0x5A, 0x91], 2, 5), flush=True)
    assert not [m for m in msgs if m.crc_ok]

@pytest.mark.parametrize("ra", [0x03, 0xE7])
def test_the_transmitters_bits_are_the_standards(ra, monkeypatch):
    """Before modulation: every bit of the burst"""
    p = rp.profile.load("gsm/rach", ncc=2, bcc=5)
    tx = p.tx()
    seen = []
    from rpps.profile.branch_tx import BranchTxRunner
    through = BranchTxRunner._through
    def keep(self, like, x, flush):
        if len(x):
            seen.append(np.asarray(x).copy())
        return through(self, like, x, flush)
    monkeypatch.setattr(BranchTxRunner, "_through", keep)
    tx({"rach": np.zeros(0, bool)}, fields={"rach": {"ra": ra}}, rate=1625e3/6, flush=True)
    sent = np.concatenate(seen)
    assert (np.real(sent) < 0).astype(int).tolist() == burst(ra, 2, 5)
