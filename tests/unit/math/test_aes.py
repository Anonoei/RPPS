"""rpps.math.aes against the published vectors (FIPS 197, RFC 4493, RFC 3610), and against the `cryptography` package where it is installed"""
import numpy as np
import pytest

from rpps.math import aes

h = bytes.fromhex

def test_fips_197_blocks():
    pt = h("00112233445566778899aabbccddeeff")
    assert aes.encrypt_block(bytes(range(16)), pt).hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"
    assert aes.encrypt_block(bytes(range(24)), pt).hex() == "dda97ca4864cdfe06eaf70a0ec0d7191"
    assert aes.encrypt_block(bytes(range(32)), pt).hex() == "8ea2b7ca516745bfeafc49904b496089"

def test_rfc_4493_cmac():
    k = h("2b7e151628aed2a6abf7158809cf4f3c")
    m = h("6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e5130c81c46a35ce411")
    for n, want in ((0, "bb1d6929e95937287fa37d129b756746"), (16, "070a16b46b4d4144f79bdd9dd04a287c"),
                    (40, "dfa66747de9ae63030ca32611497c827")):
        assert aes.cmac(k, m[:n]).hex() == want

def test_rfc_3610_packet_vector_1():
    key, nonce = bytes(range(0xC0, 0xD0)), h("00000003020100A0A1A2A3A4A5")
    got = aes.ccm_encrypt(key, nonce, bytes(range(8, 31)), bytes(range(8)), 8)
    assert got.hex() == "588c979a61c663d2f066d0c2c0f989806d5f6b61dac38417e8d12cfdf926e0"
    assert aes.ccm_decrypt(key, nonce, got, bytes(range(8)), 8) == bytes(range(8, 31))
    bad = bytearray(got)
    bad[3] ^= 1
    assert aes.ccm_decrypt(key, nonce, bytes(bad), bytes(range(8)), 8) is None

@pytest.mark.parametrize("seed", range(6))
def test_the_cryptography_package_agrees(seed):
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives.ciphers.aead import AESCCM
    from cryptography.hazmat.primitives import cmac as _cmac
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    rng = np.random.default_rng(seed)
    key = bytes(rng.integers(0, 256, (16, 24, 32)[seed % 3], dtype=np.uint8))
    data = bytes(rng.integers(0, 256, int(rng.integers(0, 70)), dtype=np.uint8))
    aad = bytes(rng.integers(0, 256, int(rng.integers(0, 20)), dtype=np.uint8))
    nonce = bytes(rng.integers(0, 256, int(rng.integers(7, 14)), dtype=np.uint8))
    tag = int(rng.choice([4, 8, 12, 16]))
    assert aes.ccm_encrypt(key, nonce, data, aad, tag) == AESCCM(key, tag).encrypt(nonce, data, aad)
    c = _cmac.CMAC(algorithms.AES(key))
    c.update(data)
    assert aes.cmac(key, data) == c.finalize()
    ctr0 = bytes(rng.integers(0, 256, 16, dtype=np.uint8))
    e = Cipher(algorithms.AES(key), modes.CTR(ctr0)).encryptor()
    assert aes.ctr(key, ctr0, data) == e.update(data) + e.finalize()

@pytest.mark.parametrize("call", [lambda: aes.encrypt_block(bytes(15), bytes(16)), lambda: aes.encrypt_block(bytes(16), bytes(15)),
                                  lambda: aes.ccm_encrypt(bytes(16), bytes(5), b""), lambda: aes.ccm_encrypt(bytes(16), bytes(13), b"", b"", 5)])
def test_refusals(call):
    with pytest.raises(ValueError):
        call()
