"""LoRa's explicit header, payload whitening and payload CRC, against gr-lora_sdr's own arithmetic"""
import numpy as np
import pytest

import rpps as rp


def nibbles_to_bits(nibbles):
    """A nibble stream as sent: each nibble's bits least significant first"""
    return np.array([(n >> k) & 1 for n in nibbles for k in range(4)], bool)

def ref_header(length, cr, has_crc):
    """The five header nibbles (gr-lora_sdr lib/header_impl.cc)"""
    h = [length >> 4, length & 15, (cr << 1) | has_crc]
    b = lambda i, m: int((h[i] & m) != 0)
    c4 = b(0, 8) ^ b(0, 4) ^ b(0, 2) ^ b(0, 1)
    c3 = b(0, 8) ^ b(1, 8) ^ b(1, 4) ^ b(1, 2) ^ b(2, 1)
    c2 = b(0, 4) ^ b(1, 8) ^ b(1, 1) ^ b(2, 8) ^ b(2, 2)
    c1 = b(0, 2) ^ b(1, 4) ^ b(1, 1) ^ b(2, 4) ^ b(2, 2) ^ b(2, 1)
    c0 = b(0, 1) ^ b(1, 2) ^ b(2, 8) ^ b(2, 4) ^ b(2, 2) ^ b(2, 1)
    return h + [c4, c3 << 3 | c2 << 2 | c1 << 1 | c0]

def ref_crc(payload):
    """gr-lora_sdr lib/crc_verif_impl.cc: CRC-16 of all but the last two bytes, XORed with those, low byte first"""
    crc = 0
    for byte in payload[:-2]:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
    crc ^= payload[-1] ^ (payload[-2] << 8)
    return [crc & 15, crc >> 4 & 15, crc >> 8 & 15, crc >> 12]

def ref_whiten(payload):
    seq, s = [], 0xFF
    for _ in payload:
        seq.append(s)
        s = ((s << 1) | bin(s & 0xB8).count("1") % 2) & 0xFF
    return [b ^ w for b, w in zip(payload, seq)]

@pytest.mark.parametrize("length,cr,has_crc", [(1, 1, 0), (16, 4, 1), (255, 2, 1), (37, 3, 0)])
def test_the_header_is_gr_lora_sdrs(length, cr, has_crc):
    h = rp.link.load("header/lora_phdr")
    bits = h.build({"len_hi": length >> 4, "len_lo": length & 15, "has_crc": has_crc, "cr": cr})
    assert np.array_equal(bits, nibbles_to_bits(ref_header(length, cr, has_crc)))
    fields, ok = h.parse(bits)
    assert ok and fields["cr"] == cr and fields["len_hi"] * 16 + fields["len_lo"] == length
    bits[3] ^= True # (any one bit of the first 12 or of the checksum)
    assert not h.parse(bits)[1]

@pytest.mark.parametrize("has_crc", [0, 1])
def test_a_frame_is_whitened_and_checked_as_gr_lora_sdr_does(rng, has_crc):
    payload = [int(b) for b in rng.integers(0, 256, 23)]
    n = len(payload)
    ref = nibbles_to_bits(ref_header(n, 3, has_crc) + [x for b in ref_whiten(payload) for x in (b & 15, b >> 4)]
                          + (ref_crc(payload) if has_crc else []))
    h = rp.link.load("header/lora_phdr")
    h.control(cr=3, has_crc=has_crc)
    plain = np.unpackbits(np.array(payload, np.uint8)).astype(bool)
    sent = np.asarray((rp.Data(plain, flush=True) * h).data)
    assert np.array_equal(sent, ref)
    h2 = rp.link.load("header/lora_phdr")
    got = np.asarray((rp.Data(sent, flush=True) / h2).data)
    assert np.array_equal(got, plain)
    if has_crc:
        sent[-3] ^= True # a payload CRC bit
        h3 = rp.link.load("header/lora_phdr")
        assert not len(np.asarray((rp.Data(sent, flush=True) / h3).data))
