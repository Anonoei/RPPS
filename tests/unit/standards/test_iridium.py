"""Iridium ring alerts (profile/iridium/ring_alert) against a burst received off the air, as iridium-toolkit reads it"""
import numpy as np

import rpps as rp

SPS, RATE = 4, 25000
# The 432 symbols after the unique word of one ring alert (IQEngine recording iridium_cf32, CC0), as the bits of their
# phase changes
RECORDED = (
    "101010101100100001011111010100101001111111000001101111001011000011110001101100001001111101000110111111111011001000010010"
    "001101010010001010100110010010111000010011001101001110111111011100100101000000011000000100101100100001000100000011010100"
    "010101000010011000100000000001001101001110001000111111111111111111111111111111111111111111111111111111111111111110010111"
    "101011011011001100111110011101000011010100100100011001101001011110101101101100110011111001110100001101010010010001100110"
    "100101111010110110110011001111100111010000110101001001000110011010010111101011011011001100111110011101000011010100100100"
    "011001101001011110101101101100110011111001110100001101010010010001100110100101111010110110110011001111100111010000110101"
    "001001000110011010010111101011011011001100111110011101000011010100100100011001101001011110101101101100110011111001110100"
    "001101010010010001100110")
UNIQUE = "001100000011000011110011"

def page(tmsi, msc=1, zero1=0, zero2=0):
    return {"tmsi": tmsi, "zero1": zero1, "msc": msc, "zero2": zero2}

FILL = int("101000100111001110111" + "010101000100010111000", 2)
FIELDS = {"sat": 74, "beam": 15, "x": -281, "y": -1269, "z": 921, "interval": 48, "slot": 1, "eip": 0, "sub_band": 7}
PAGED = [page(0x0CAA7B4B), page(0x02446B61), page(0x0D02A51A), page(0xFFFFFFFF, 31, 3, 7)]
PAGES = PAGED + [page(FILL >> 10, FILL >> 3 & 31, FILL >> 8 & 3, FILL & 7)]*8
TURNS = {"00": 0, "10": 1, "11": 2, "01": 3}

def modulate(bits):
    """64 symbols of carrier, the unique word and the bits, as DQPSK through a root raised cosine"""
    s = "00"*64 + UNIQUE + bits
    phase = np.cumsum([TURNS[s[i:i + 2]] for i in range(0, len(s), 2)])*np.pi/2
    up = np.zeros(len(phase)*SPS, complex)
    up[::SPS] = np.exp(1j*phase)
    t = (np.arange(-8*SPS, 8*SPS + 1) + 1e-6)/SPS
    a = 0.4
    h = (np.sin(np.pi*t*(1 - a)) + 4*a*t*np.cos(np.pi*t*(1 + a)))/(np.pi*t*(1 - (4*a*t)**2))
    x = np.concatenate((np.zeros(6000), np.convolve(up, h)/2, np.zeros(9000)))
    rng = np.random.default_rng(2)
    return (x + 0.01*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def read(x):
    rx = rp.profile.load("iridium/ring_alert").rx()
    rx(rp.Data(x, Fs=RATE*SPS, sps=SPS, flush=True))
    return [m.fields for m in rx.take_messages() if m.crc_ok is not False]

def test_received():
    got = read(modulate(RECORDED))
    assert [{k: m[k] for k in FIELDS} for m in got] == [FIELDS]
    assert got[0]["pages"] == PAGED

def test_the_transmitter_sends_what_was_on_the_air():
    tx = rp.profile.load("iridium/ring_alert").tx()
    sent = tx([rp.Data(np.zeros(0, bool), Fs=RATE*2, sps=1)], fields={**FIELDS, "pages": PAGES})
    y = np.concatenate([np.asarray(o.data) for o in (sent, tx.flush()) if o is not None])
    found = []
    for k in range(SPS):
        z = y[k::SPS]
        steps = np.round(np.angle(z[1:]*z[:-1].conj())/(np.pi/2)).astype(int) % 4
        s = "".join(("00", "10", "11", "01")[v] for v in steps)
        found.append(UNIQUE[2:] + RECORDED in s)
    assert any(found)

def test_the_receiver_reads_the_transmitter():
    tx = rp.profile.load("iridium/ring_alert").tx()
    sent = tx([rp.Data(np.zeros(0, bool), Fs=RATE*2, sps=1)], fields={**FIELDS, "pages": PAGES})
    y = np.concatenate([np.asarray(o.data) for o in (sent, tx.flush()) if o is not None])
    x = np.concatenate((np.zeros(6000), y, np.zeros(9000)))
    rng = np.random.default_rng(3)
    x = (x + 0.01*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    assert [m["pages"] for m in read(x)] == [PAGED]
