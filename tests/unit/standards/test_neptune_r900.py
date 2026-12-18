"""Neptune R900 water meter radios (profile/neptune/r900) against a message received off the air, as rtl_433 reads it"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 8, 32768.0
# The 21 five-bit symbols as received: 16 of message, 5 of Reed-Solomon parity
CODEWORD = [11, 16, 18, 11, 22, 17, 21, 3, 16, 16, 3, 3, 2, 1, 0, 0, 30, 1, 8, 22, 17]
BITS = "".join(f"{s:05b}" for s in CODEWORD[:16])
NAMES = (("id", 32), ("unknown", 4), ("type", 4), ("unknown2", 3), ("no_use", 3), ("backflow", 2), ("consumption", 24),
         ("wrap", 3), ("leak", 3), ("leak_now", 2))
FIELDS, at = {}, 0
for name, n in NAMES:
    FIELDS[name], at = int(BITS[at:at + n], 2), at + n
DIGITS = ("0011", "0101", "0110", "1100", "1010", "1001")

def chips(symbols):
    word = f"{0x555555A9666965:055b}"
    return [int(c) for c in word + "".join(DIGITS[s//6] + DIGITS[s % 6] for s in symbols)]

def modulate(symbols, hold=0):
    c = chips(symbols)
    x = np.repeat(c, SPS).astype(float)
    for k in np.flatnonzero(np.diff(c) == -1): # A mark held on into the space after it
        x[(k + 1)*SPS:(k + 1)*SPS + hold] = 1
    x = np.concatenate((np.zeros(3000), x, np.zeros(9000)))
    rng = np.random.default_rng(len(symbols) + hold)
    return (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def read(x):
    rx = rp.profile.load("neptune/r900").rx()
    rx(rp.Data(x, Fs=RATE*SPS, sps=SPS, flush=True))
    return [{k: m.fields[k] for k in FIELDS} for m in rx.take_messages() if m.crc_ok is not False]

def test_the_message():
    assert FIELDS["id"] == 1545911110

@pytest.mark.parametrize("hold", [0, 2, 3])
def test_received(hold):
    assert read(modulate(CODEWORD, hold)) == [FIELDS]

def test_wrong_symbols_are_corrected():
    wrong = list(CODEWORD)
    wrong[4], wrong[12] = 7, 25
    assert read(modulate(wrong, 2)) == [FIELDS]

def test_the_transmitter_sends_what_was_on_the_air():
    tx = rp.profile.load("neptune/r900").tx()
    sent = tx([rp.Data(np.zeros(0, bool), Fs=RATE, sps=1)], fields=FIELDS)
    x = np.concatenate([np.abs(np.asarray(o.data)) for o in (sent, tx.flush()) if o is not None])
    want = "10"*4 + "".join(map(str, chips(CODEWORD))) # (eight more preamble chips than the receiver looks for, as the meters send)
    assert any(want in "".join("1" if v > 0.5*x.max() else "0" for v in x[k::SPS]) for k in range(SPS))
