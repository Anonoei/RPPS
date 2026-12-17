"""A LoRa encoder written from gr-lora_sdr (modulate, whitening, hamming_enc, interleaver, gray_demap, header, add_crc):
the implicit-header frame of the shipped lora/implicit profile (coding rate 4/8, low data rate optimization), and the
explicit-header frame of any coding rate. Used by tests/unit/standards/test_lora.py and tests/unit/analysis/burst"""
import numpy as np


def whitening(n):
    state, out = 0xFF, []
    for _ in range(n):
        out.append(state)
        state = ((state << 1) | (bin(state & 0xB8).count("1") & 1)) & 0xFF
    return out

def symbols(payload, sf):
    nibbles = [v for b, w in zip(payload, whitening(len(payload))) for v in ((b ^ w) & 15, (b ^ w) >> 4)]
    words = []
    for n in nibbles:
        d = [(n >> i) & 1 for i in range(4)]
        words.append(d + [d[0] ^ d[1] ^ d[2], d[1] ^ d[2] ^ d[3], d[0] ^ d[1] ^ d[3], d[0] ^ d[2] ^ d[3]])
    k = sf - 2
    words += [[0]*8]*(-len(words) % k)
    out = []
    for b in range(0, len(words), k):
        for i in range(8):
            bits = [words[b + (i - j - 1) % k][i] for j in range(k)]
            v = int("".join(map(str, bits + [sum(bits) % 2, 0])), 2)
            gray, shift = v, 1
            while v >> shift:
                gray ^= v >> shift
                shift += 1
            out.append((gray + 1) % (1 << sf))
    return out

def symbol(value, sf):
    N = 1 << sf
    n = np.arange(N)
    fold = np.where(n < N - value, 0.5, 1.5)
    return np.exp(2j*np.pi*(n*n/(2*N) + (value/N - fold)*n))

def frame(payload, sf, sync=0x12):
    up = symbol(0, sf)
    head = [up]*8 + [symbol((sync >> 4) << 3, sf), symbol((sync & 15) << 3, sf), up.conj(), up.conj(), up[:len(up)//4].conj()]
    return np.concatenate(head + [symbol(s, sf) for s in symbols(payload, sf)])

def crc_nibbles(payload):
    crc = 0
    for byte in payload[:-2]:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
    crc ^= payload[-1] ^ (payload[-2] << 8)
    return [crc & 15, crc >> 4 & 15, crc >> 8 & 15, crc >> 12]

def header_nibbles(length, cr, has_crc):
    h = [length >> 4, length & 15, (cr << 1) | has_crc]
    b = lambda i, m: int((h[i] & m) != 0)
    c4 = b(0, 8) ^ b(0, 4) ^ b(0, 2) ^ b(0, 1)
    c3 = b(0, 8) ^ b(1, 8) ^ b(1, 4) ^ b(1, 2) ^ b(2, 1)
    c2 = b(0, 4) ^ b(1, 8) ^ b(1, 1) ^ b(2, 8) ^ b(2, 2)
    c1 = b(0, 2) ^ b(1, 4) ^ b(1, 1) ^ b(2, 4) ^ b(2, 2) ^ b(2, 1)
    c0 = b(0, 1) ^ b(1, 2) ^ b(2, 8) ^ b(2, 4) ^ b(2, 2) ^ b(2, 1)
    return h + [c4, c3 << 3 | c2 << 2 | c1 << 1 | c0]

def codeword(nibble, cr):
    d = [(nibble >> i) & 1 for i in range(4)]
    if cr == 1:
        return d + [d[0] ^ d[1] ^ d[2] ^ d[3]]
    return (d + [d[0] ^ d[1] ^ d[2], d[1] ^ d[2] ^ d[3], d[0] ^ d[1] ^ d[3], d[0] ^ d[2] ^ d[3]])[:4 + cr]

def explicit_symbols(payload, sf, cr, has_crc, ldro):
    white = [b ^ w for b, w in zip(payload, whitening(len(payload)))]
    nibbles = header_nibbles(len(payload), cr, has_crc) + [v for b in white for v in (b & 15, b >> 4)]
    if has_crc:
        nibbles += crc_nibbles(list(payload))
    out, at, first = [], 0, True
    while at < len(nibbles):
        reduced = first or ldro
        s, k = sf - 2*reduced, 4 if first else cr
        words = [codeword(n, k) for n in nibbles[at:at + s]]
        words += [[0]*(4 + k)]*(s - len(words))
        at += s
        for i in range(4 + k):
            bits = [words[(i - j - 1) % s][i] for j in range(s)]
            if reduced:
                bits += [sum(bits) % 2, 0]
            v = int("".join(map(str, bits)), 2)
            gray, shift = v, 1
            while v >> shift:
                gray ^= v >> shift
                shift += 1
            out.append((gray + 1) % (1 << sf))
        first = False
    return out

def explicit_frame(payload, sf, cr=4, has_crc=1, ldro=0, sync=0x12):
    """Samples (one a chip) of an explicit-header frame: 8 up-chirps, the sync word's two symbols, 2.25 down-chirps,
    the header and the payload (and its CRC)"""
    up = symbol(0, sf)
    head = [up]*8 + [symbol((sync >> 4) << 3, sf), symbol((sync & 15) << 3, sf), up.conj(), up.conj(), up[:len(up)//4].conj()]
    return np.concatenate(head + [symbol(s, sf) for s in explicit_symbols(payload, sf, cr, has_crc, ldro)])
