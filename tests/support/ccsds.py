"""Space link signals for the CCSDS, GOES and Meteor profile tests: impairments, blockwise receive, AOS frames"""
import numpy as np

import rpps as rp
from rpps.link.header import Header
from rpps.link.packets import Packets

CUTS = (9999, 1, 0, 333, 20000) # block lengths, cycled

def impair(x, sps, esn0=None, cfo=0.0, phase=0.0, tau=0.0, seed=0, lead=211, power=None):
    """x after `lead` silent samples, delayed by `tau` samples, turned by `phase` and `cfo` (cycles a symbol), in noise at
    Es/N0 (over x's mean power, or `power`)"""
    x = np.asarray(x).astype(np.complex128)
    power = np.mean(np.abs(x)**2) if power is None else power
    y = np.concatenate((np.zeros(lead), x, np.zeros(200)))
    if tau:
        y = np.fft.ifft(np.fft.fft(y)*np.exp(-2j*np.pi*np.fft.fftfreq(len(y))*tau))
    y = y*np.exp(1j*(2*np.pi*cfo/sps*np.arange(len(y)) + phase))
    if esn0 is not None:
        rng = np.random.default_rng(seed)
        n0 = power*sps/10**(esn0/10)
        y = y + np.sqrt(n0/2)*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))
    return y.astype(np.complex64)

def receive(profile, x, Fs, sps, cuts=CUTS):
    """The messages of x fed to the profile's receiver in blocks of the `cuts` lengths, cycled (None: all at once)"""
    rx, out, stream, i, k = profile.rx(), [], None, 0, 0
    while True:
        n = len(x) if cuts is None else cuts[k % len(cuts)]
        d = rp.Data(x[i:i + n], Fs=Fs, sps=sps, stream=stream, flush=i + n >= len(x))
        stream = d.stream
        rx(d)
        out += rx.take_messages()
        i, k = i + n, k + 1
        if i >= len(x):
            return out

def space_packet(rng, apid, count, n):
    head = [apid >> 8, apid & 255, 0xC0 | (count >> 8), count & 255, (n - 1) >> 8, (n - 1) & 255]
    return bytes(head) + rng.integers(0, 256, n).astype(np.uint8).tobytes()

def aos_frames(rng, count, size, insert=0, vcid=5, scid=0x5A, first=1000):
    """`count` AOS frames of `size` bytes (header, `insert` bytes, M_PDU), space packets back to back across them:
    (frames, the packets whole inside them)"""
    zone = size - 6 - insert - 2
    packets, starts, stream = [], [], b""
    while len(stream) < count*zone + 400:
        p = space_packet(rng, 64 + len(packets) % 3, len(packets), int(rng.integers(20, 700)))
        starts.append(len(stream))
        packets.append(p)
        stream += p
    frames = []
    for f in range(count):
        a = f*zone
        fhp = next((s - a for s in starts if a <= s < a + zone), 2047)
        head = (1 << 46) | (scid << 38) | (vcid << 32) | ((first + f) << 8)
        frames.append(head.to_bytes(6, "big") + bytes(insert) + fhp.to_bytes(2, "big") + stream[a:a + zone])
    return frames, [p for p, s in zip(packets, starts) if s + len(p) <= count*zone]

def transmit_frames(profile, frames, Fs=4e6):
    """Whole transfer frames through the profile's transmit side from below its header and packet steps"""
    d = rp.Data(np.frombuffer(b"".join(frames), np.uint8), Fs=Fs, sps=1, flush=True)
    for how, op in profile.tx():
        if not isinstance(op, (Header, Packets)):
            d = d*op if how == "*" else d + op
    return d
