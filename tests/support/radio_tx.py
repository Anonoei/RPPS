"""Transmitters written without rpps, for the tests of profiles read from standards: bit fields, convolutional encoding,
CRCs, block codes by polynomial division, pulse-shaped FSK, and receiving a capture with a profile in blocks"""
import numpy as np

import rpps as rp

def field(v, n):
    """v as n bits, most significant first"""
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], np.uint8)

def value(bits):
    return int("".join(str(int(b)) for b in bits), 2)

def octets(data):
    return np.unpackbits(np.frombuffer(bytes(data), np.uint8))

def conv(msg, polys, flush=0):
    """Rate 1/len(polys) convolutional code: polys as the delays each output XORs ((0, 3, 4): 1 + D^3 + D^4), `flush`
    zeros after the message, the outputs of each input bit in order"""
    u = list(int(b) for b in msg) + [0]*flush
    return np.array([sum(u[i - d] for d in p if i >= d) & 1 for i in range(len(u)) for p in polys], np.uint8)

def puncture(coded, pattern):
    """Keep the bits where the pattern (repeated) has a 1"""
    keep = np.resize(np.asarray(pattern, bool), len(coded))
    return coded[keep]

def crc(bits, width, poly, init=0, xorout=0):
    """An unreflected CRC over bits, as a shift register"""
    r, mask = init, (1 << width) - 1
    for b in bits:
        top = (r >> (width - 1)) & 1
        r = (r << 1) & mask
        if top ^ int(b):
            r ^= poly
    return r ^ xorout

def remainder(value_, bits, gen):
    """value_ (bits wide) times x^deg(gen), modulo the generator polynomial gen (with its top term): the check bits of a
    systematic cyclic code"""
    deg = gen.bit_length() - 1
    r = value_ << deg
    for i in range(bits + deg - 1, deg - 1, -1):
        if r >> i & 1:
            r ^= gen << (i - deg)
    return r

def rrc(beta, sps, span=8):
    """Root raised cosine taps, summing to sps (a level held gives that level)"""
    t = np.arange(-span*sps//2, span*sps//2 + 1)/sps
    h = np.empty(len(t))
    for i, x in enumerate(t):
        if abs(x) < 1e-9:
            h[i] = 1 - beta + 4*beta/np.pi
        elif abs(abs(x) - 1/(4*beta)) < 1e-9:
            h[i] = beta/np.sqrt(2)*((1 + 2/np.pi)*np.sin(np.pi/(4*beta)) + (1 - 2/np.pi)*np.cos(np.pi/(4*beta)))
        else:
            h[i] = (np.sin(np.pi*x*(1 - beta)) + 4*beta*x*np.cos(np.pi*x*(1 + beta)))/(np.pi*x*(1 - (4*beta*x)**2))
    return h*sps/h.sum()

def fsk(levels, sps, rate, deviation, pulse=None, esn0=None, seed=0, phase=0.4):
    """Frequency modulation: `levels` (symbols) times `deviation` Hz, shaped by `pulse` (taps at sps, summing to sps;
    None: held for the symbol), at rate*sps samples a second. esn0: noise at that Es/N0 [dB] (None: almost none)"""
    levels = np.asarray(levels, float)
    if pulse is None:
        f = np.repeat(levels, sps)
    else:
        up = np.zeros(len(levels)*sps)
        up[::sps] = levels
        f = np.convolve(up, pulse)[len(pulse)//2:][:len(up)]
    x = np.exp(1j*(2*np.pi*np.cumsum(f*deviation)/(rate*sps) + phase))
    sigma = 1e-3 if esn0 is None else np.sqrt(sps/10**(esn0/10)/2)
    rng = np.random.default_rng(seed)
    return (x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(profile, x, rate, sps, block=None, **params):
    """The messages `profile` reads from x (at rate*sps samples a second), given in blocks of `block` samples"""
    rx, msgs = rp.profile.load(profile, **params).rx(), []
    for blk in rp.source.Memory(x, Fs=rate*sps, sps=sps)(block or len(x)):
        blk + rx
        msgs += rx.take_messages()
    return msgs
