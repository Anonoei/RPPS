"""Bluetooth BR/EDR packets built from the Core spec Vol 2 Part B text (access code, HEC, whitening, header), for the tests"""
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

def gfsk(bits, **kw):
    """The burst of bits at SPS samples a bit, modulation index 0.32"""
    return radio_tx.gfsk(bits, SPS, 0.32, **kw)
