"""DECT test signals: the S-field words, the A-field with its R-CRC (EN 300 175-3) and GFSK at 1.152 Mbit/s"""
import numpy as np

SPS = 4
RFP_S = [int(c) for c in "10101010101010101110100110001010"]
PP_S = [1 - b for b in RFP_S]

def r_crc(bits):
    """x^16 + x^10 + x^8 + x^7 + x^3 + 1 by long division, the last check bit inverted"""
    reg = 0
    for b in bits:
        top = ((reg >> 15) & 1) ^ b
        reg = (reg << 1) & 0xFFFF
        if top:
            reg ^= 0x0589
    reg ^= 1
    return [(reg >> (15 - i)) & 1 for i in range(16)]

def a_field(ta, q1, ba, q2, tail):
    head = [(ta >> 2) & 1, (ta >> 1) & 1, ta & 1, q1, (ba >> 2) & 1, (ba >> 1) & 1, ba & 1, q2]
    body = head + [int(b) for b in tail]
    return body + r_crc(body)

def gfsk(bits, sps=SPS, h=0.5, bt=0.5, lead=30):
    nrz = np.repeat(2.0*np.array(bits) - 1, sps)
    t = np.arange(-2*sps, 2*sps + 1)/sps
    g = np.exp(-t**2/(2*(np.sqrt(np.log(2))/(2*np.pi*bt))**2))
    phase = np.pi*h*np.cumsum(np.convolve(nrz, g/g.sum(), "same"))/sps
    x = np.concatenate((np.zeros(lead*sps, complex), np.exp(1j*phase), np.zeros(lead*sps, complex)))
    rng = np.random.default_rng(len(bits))
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
