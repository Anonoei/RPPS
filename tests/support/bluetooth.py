"""Bluetooth BR/EDR packets built from the Core spec Vol 2 Part B text (access code, HEC, whitening, header), for the tests"""
import numpy as np

from . import radio_tx
from .radio_tx import lsb, whitener

SPS = 4

def hec(bits, uap):
    """Figure 7.3: g = D^8 + D^7 + D^5 + D^2 + D + 1, UAP0 in position 0, read out from position 7 first"""
    reg = lsb(uap, 8)
    for b in bits:
        fb = b ^ reg[7]
        reg = [fb] + reg[:7]
        for k in (1, 2, 5, 7):
            reg[k] ^= fb
    return reg[::-1]

def whiten(bits, clk):
    """Figure 7.9: x^7 + x^4 + 1, CLK1 in position 0 and a one in position 6"""
    return whitener(bits, [4], lsb(clk, 6) + [1])

def access_code(lap):
    """Section 6.3.3: the (64,30) code of the LAP and a Barker sequence under the PN overlay, with the preamble and the trailer"""
    a = lsb(lap, 24)
    barker = [0, 0, 1, 1, 0, 1] if a[23] == 0 else [1, 1, 0, 0, 1, 0]
    pn = [(0x3F2A33DD69B121C1 >> (63 - i)) & 1 for i in range(64)]
    x = a + barker
    xt = [x[i] ^ pn[34 + i] for i in range(30)]
    g = [(0o260534236651 >> i) & 1 for i in range(35)]
    rem = [0]*34 + xt # D^34 x(D), reduced by long division
    for i in range(63, 33, -1):
        if rem[i]:
            rem = [r ^ (g[j - i + 34] if 0 <= j - i + 34 < 35 else 0) for j, r in enumerate(rem)]
    s = [((rem[i] if i < 34 else xt[i - 34]) ^ pn[i]) for i in range(64)]
    preamble = [0, 1, 0, 1] if s[0] == 0 else [1, 0, 1, 0]
    trailer = [1, 0, 1, 0] if s[63] == 0 else [0, 1, 0, 1]
    return preamble + s + trailer

def header(lt_addr, type_, flow, arqn, seqn, uap, clk):
    h = lsb(lt_addr, 3) + lsb(type_, 4) + [flow, arqn, seqn]
    return [b for bit in whiten(h + hec(h, uap), clk) for b in (bit,)*3]

def crc16(bits, uap):
    """Section 7.1.2: CRC-CCITT, the register's first 8 positions the UAP, read out from position 15 first"""
    r = radio_tx.crc(bits, 16, 0x1021, init=uap)
    return [(r >> (15 - i)) & 1 for i in range(16)]

def dh1(lt_addr, type_, flow, arqn, seqn, uap, clk, data, l_ch=2, pflow=1, whitened=True):
    """The 54 header bits and the payload bits of a DH1 packet (payload header, data, CRC-16), whitened as one run"""
    h = lsb(lt_addr, 3) + lsb(type_, 4) + [flow, arqn, seqn]
    h += hec(h, uap)
    body = lsb(l_ch, 2) + [pflow] + lsb(len(data), 5) + [b for byte in data for b in lsb(byte, 8)]
    body += crc16(body, uap)
    bits = whiten(h + body, clk) if whitened else h + body
    return [b for bit in bits[:18] for b in (bit,)*3] + bits[18:]

def fec23(bits):
    """Figure 7.11 and 7.5: the (15,10) shortened Hamming code by its LFSR (g = D^5 + D^4 + D^2 + 1), the information bits fed in
    first bit first and the five parity bits shifted out after them; zero tail bits bring the payload to a multiple of 10"""
    bits = list(bits) + [0]*(-len(bits) % 10)
    out = []
    for k in range(0, len(bits), 10):
        reg = [0]*5 # (D^0 .. D^4's inputs; S1, S2 in position 1: the feedback is the input and the last cell)
        for b in bits[k:k + 10]:
            fb = b ^ reg[4]
            reg = [fb, reg[0], reg[1] ^ fb, reg[2], reg[3] ^ fb] # (taps at D^0, D^2, D^4)
        out += bits[k:k + 10] + reg[::-1]
    return out

def acl(lt_addr, type_, flow, arqn, seqn, uap, clk, data, long=False, fec=False, l_ch=2, pflow=1):
    """The 54 header bits and the payload bits of a DH1/DH3/DH5 (or, with `fec`, DM1/DM3/DM5) packet: the 1-byte payload header
    (`long` False: LENGTH 5 bits) or the 2-byte one (Figure 6.13: LENGTH 10 bits, 3 reserved), the data and the CRC-16,
    whitened as one run, the payload header and data in the 2/3 FEC if `fec`"""
    h = lsb(lt_addr, 3) + lsb(type_, 4) + [flow, arqn, seqn]
    h += hec(h, uap)
    body = lsb(l_ch, 2) + [pflow] + (lsb(len(data), 10) + [0, 0, 0] if long else lsb(len(data), 5))
    body += [b for byte in data for b in lsb(byte, 8)]
    body += crc16(body, uap)
    bits = whiten(h + body, clk)
    payload = fec23(bits[18:]) if fec else bits[18:]
    return [b for bit in bits[:18] for b in (bit,)*3] + payload

def gfsk(bits, **kw):
    """The burst of bits at SPS samples a bit, modulation index 0.32"""
    return radio_tx.gfsk(bits, SPS, 0.32, **kw)


def fhs(lt_addr, flow, arqn, seqn, uap, clk, lap, nap, cod, parity, clk27, psm=0, sr=0, eir=0, hdr_lt=0):
    """The 54 header bits and the 240 payload bits of an FHS packet (6.5.1.4, Table 6.2's field order): the header's TYPE is 2, the payload's
    144 bits (parity, LAP, EIR, undefined, SR, reserved, UAP, NAP, class of device, LT_ADDR, CLK27-2, page scan mode) and the CRC-16,
    whitened as one run and the payload in the 2/3 FEC"""
    h = lsb(hdr_lt, 3) + lsb(2, 4) + [flow, arqn, seqn]
    h += hec(h, uap)
    body = lsb(parity, 34) + lsb(lap, 24) + [eir, 0] + lsb(sr, 2) + [0, 0] + lsb(uap, 8) + lsb(nap, 16) + lsb(cod, 24) + lsb(lt_addr, 3)
    body += lsb(clk27, 26) + lsb(psm, 3)
    body += crc16(body, uap)
    bits = whiten(h + body, clk)
    return [b for bit in bits[:18] for b in (bit,)*3] + fec23(bits[18:])


def hv(lt_addr, flow, arqn, seqn, uap, clk, data, packet):
    """The 54 header bits and the 240 payload bits of an HV1 (10 bytes, each bit sent three times), HV2 (20 bytes, the 2/3 FEC) or
    HV3 (30 bytes, none) packet (6.5.2): the voice bytes least significant bit first, whitened with the header"""
    type_ = {"hv1": 5, "hv2": 6, "hv3": 7}[packet]
    h = lsb(lt_addr, 3) + lsb(type_, 4) + [flow, arqn, seqn]
    h += hec(h, uap)
    bits = whiten(h + [b for byte in data for b in lsb(byte, 8)], clk)
    payload = {"hv1": lambda b: [x for x in b for _ in range(3)], "hv2": fec23, "hv3": list}[packet](bits[18:])
    return [b for bit in bits[:18] for b in (bit,)*3] + payload


def ev(lt_addr, flow, arqn, seqn, uap, clk, data, packet):
    """The 54 header bits and the payload bits of an EV3 (up to 30 bytes), EV4 (up to 120, the 2/3 FEC) or EV5 (up to 180) packet (6.5.2.4-6):
    the data and the CRC-16 with no payload header, whitened as one run"""
    type_ = {"ev3": 7, "ev4": 12, "ev5": 13}[packet]
    h = lsb(lt_addr, 3) + lsb(type_, 4) + [flow, arqn, seqn]
    h += hec(h, uap)
    body = [b for byte in data for b in lsb(byte, 8)]
    body += crc16(body, uap)
    bits = whiten(h + body, clk)
    return [b for bit in bits[:18] for b in (bit,)*3] + (fec23(bits[18:]) if packet == "ev4" else bits[18:])


SYNC_BITS = { # Part B 6.6.1: the bits that generate the synchronization sequence through the modulator
    2: [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1],
    3: [0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0]}
PHASE = { # Part A tables 3.3 and 3.4: the bits of a symbol and its phase change, in units of pi/4
    2: {(0, 0): 1, (0, 1): 3, (1, 1): -3, (1, 0): -1},
    3: {(0, 0, 0): 0, (0, 0, 1): 1, (0, 1, 1): 2, (0, 1, 0): 3, (1, 1, 0): 4, (1, 1, 1): -3, (1, 0, 1): -2, (1, 0, 0): -1}}

def edr_payload(uap, clk, data, l_ch=2, pflow=1):
    """The bits after the packet header of an EDR ACL packet (Part B 6.6.2): the 2-byte payload header, the data and the CRC-16,
    whitened on from the header's 18 bits (the header here only to run the whitening on)"""
    body = lsb(l_ch, 2) + [pflow] + lsb(len(data), 10) + [0, 0, 0] + [b for byte in data for b in lsb(byte, 8)]
    body += crc16(body, uap)
    return whiten([0]*18 + body, clk)[18:]

def edr_burst(header_bits, payload, mod=2, guard_us=5, lead=60, tail=60, noise=0.03, cfo=0.0, seed=0, phase=0.7):
    """A Bluetooth EDR packet at SPS samples a symbol: the GFSK bits (access code and header), a guard time of the carrier held,
    the DPSK synchronization sequence and `payload` bits (zero padded to whole symbols) and two zero trailer symbols, differentially
    encoded from a reference symbol of `phase` and shaped by a root raised cosine of roll-off 0.4"""
    gf = radio_tx.gfsk(header_bits, SPS, 0.32, lead=0, tail=0, noise=0)
    guard = np.full(guard_us*SPS, gf[-1])
    n = mod + 0
    bits = SYNC_BITS[mod] + list(payload)
    bits += [0]*(-len(bits) % n) + [0]*(2*n)
    step = np.array([PHASE[mod][tuple(bits[i:i + n])] for i in range(0, len(bits), n)])*np.pi/4
    sym = np.exp(1j*(phase + np.concatenate(([0], np.cumsum(step)))))
    dp = radio_tx.linear(sym, SPS, radio_tx.rrc(0.4, SPS))
    x = np.concatenate((np.zeros(lead*SPS, complex), gf, guard, dp*gf[-1]/abs(gf[-1]), np.zeros(tail*SPS, complex)))
    x *= np.exp(2j*np.pi*cfo*np.arange(len(x))/(1e6*SPS))
    rng = np.random.default_rng(seed)
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def edr_ev_payload(uap, clk, data):
    """The bits after the packet header of a 2-EV3, 3-EV3, 2-EV5 or 3-EV5 packet (6.5.3): the data and the CRC-16, no payload
    header, whitened on from the header's 18 bits"""
    body = [b for byte in data for b in lsb(byte, 8)]
    body += crc16(body, uap)
    return whiten([0]*18 + body, clk)[18:]

def aux1(lt_addr, flow, arqn, seqn, uap, clk, data, l_ch=2, pflow=1):
    """The 54 header bits and the payload bits of an AUX1 packet (6.5.4.7): the 1-byte payload header and the data, no CRC, no FEC"""
    h = lsb(lt_addr, 3) + lsb(9, 4) + [flow, arqn, seqn]
    h += hec(h, uap)
    body = lsb(l_ch, 2) + [pflow] + lsb(len(data), 5) + [b for byte in data for b in lsb(byte, 8)]
    bits = whiten(h + body, clk)
    return [b for bit in bits[:18] for b in (bit,)*3] + bits[18:]

def dv(lt_addr, flow, arqn, seqn, uap, clk, voice, data, l_ch=2, pflow=1):
    """The 54 header bits and the payload bits of a DV packet (6.5.2.4): the 80 voice bits, then the data field (the payload header, the
    data and the CRC-16 over it alone) in the 2/3 FEC, the voice and data whitened with the header as one run"""
    h = lsb(lt_addr, 3) + lsb(8, 4) + [flow, arqn, seqn]
    h += hec(h, uap)
    field = lsb(l_ch, 2) + [pflow] + lsb(len(data), 5) + [b for byte in data for b in lsb(byte, 8)]
    field += crc16(field, uap)
    v = [b for byte in voice for b in lsb(byte, 8)]
    bits = whiten(h + v + field, clk)
    return [b for bit in bits[:18] for b in (bit,)*3] + bits[18:98] + fec23(bits[98:])
