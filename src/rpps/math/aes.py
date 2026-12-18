"""AES (FIPS 197) and the modes standards build on it, for a key a caller supplies: ECB blocks, CTR, CMAC (RFC 4493, NIST SP
800-38B) and CCM (NIST SP 800-38C, RFC 3610: Bluetooth LE, IEEE 802.15.4 and 802.11 CCMP, Zigbee). Bytes in, bytes out.

Plain Python and table driven: it reads a captured link's encrypted frames with a key it is given, it is not a fast or
side-channel safe cipher. Nothing here recovers a key.

    aes.encrypt_block(key, block)                 16 bytes (the key: 16, 24 or 32 bytes)
    aes.ctr(key, counter_block, data)             the 128-bit counter block incremented as a big endian number per block
    aes.cmac(key, message)                        16 bytes
    aes.ccm_encrypt(key, nonce, data, aad, tag_len)  -> ciphertext + tag;   aes.ccm_decrypt(...) -> data, or None if the tag fails
"""
from .. import _strings

_s = _strings.of(__name__)

def _xtime(a):
    a <<= 1
    return (a ^ 0x11B) & 0xFF if a & 0x100 else a

def _tables():
    exp, log, x = [0]*512, [0]*256, 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x ^= _xtime(x) # times 3: the generator
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    sbox = [0]*256
    for a in range(256):
        inv = 0 if a == 0 else exp[255 - log[a]]
        s = inv
        for _ in range(4):
            inv = ((inv << 1) | (inv >> 7)) & 0xFF
            s ^= inv
        sbox[a] = s ^ 0x63
    return sbox

_SBOX = _tables()
_MUL2 = [_xtime(a) for a in range(256)]
_MUL3 = [_xtime(a) ^ a for a in range(256)]
_ROUNDS = {16: 10, 24: 12, 32: 14}
_KEYS = {}

def _expand(key):
    key = bytes(key)
    if len(key) not in _ROUNDS:
        raise ValueError(_s.aes_key_of_16_24_or(len_key=len(key)))
    got = _KEYS.get(key)
    if got is not None:
        return got
    nk, rounds = len(key)//4, _ROUNDS[len(key)]
    w, rcon = [list(key[4*i:4*i + 4]) for i in range(nk)], 1
    for i in range(nk, 4*(rounds + 1)):
        t = list(w[i - 1])
        if i % nk == 0:
            t = [_SBOX[b] for b in t[1:] + t[:1]]
            t[0] ^= rcon
            rcon = _xtime(rcon)
        elif nk > 6 and i % nk == 4:
            t = [_SBOX[b] for b in t]
        w.append([a ^ b for a, b in zip(w[i - nk], t)])
    out = [sum(w[4*r:4*r + 4], []) for r in range(rounds + 1)]
    if len(_KEYS) > 64:
        _KEYS.clear()
    _KEYS[key] = out
    return out

_SHIFT = [0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11] # state byte i of the output comes from this input byte

def encrypt_block(key, block):
    """One 16-byte block encrypted"""
    if len(block) != 16:
        raise ValueError(_s.aes_block_of_16_bytes())
    rk = _expand(key)
    s = [b ^ k for b, k in zip(block, rk[0])]
    for r in range(1, len(rk)):
        s = [_SBOX[s[i]] for i in _SHIFT]
        if r < len(rk) - 1:
            t = []
            for c in range(0, 16, 4):
                a0, a1, a2, a3 = s[c:c + 4]
                t += [_MUL2[a0] ^ _MUL3[a1] ^ a2 ^ a3, a0 ^ _MUL2[a1] ^ _MUL3[a2] ^ a3,
                      a0 ^ a1 ^ _MUL2[a2] ^ _MUL3[a3], _MUL3[a0] ^ a1 ^ a2 ^ _MUL2[a3]]
            s = t
        s = [b ^ k for b, k in zip(s, rk[r])]
    return bytes(s)

def _xor(a, b):
    return bytes(x ^ y for x, y in zip(a, b))

def ctr(key, counter, data):
    """`data` XORed with the keystream of the 16-byte `counter` block, which counts up (big endian, all 128 bits) per block"""
    if len(counter) != 16:
        raise ValueError(_s.a_counter_block_of_16_bytes())
    n, out = int.from_bytes(counter, "big"), bytearray()
    for i in range(0, len(data), 16):
        out += _xor(data[i:i + 16], encrypt_block(key, (n & (1 << 128) - 1).to_bytes(16, "big")))
        n += 1
    return bytes(out)

def _double(b):
    n = int.from_bytes(b, "big") << 1
    return (n ^ (0x87 if n >> 128 else 0)).to_bytes(17, "big")[1:]

def cmac(key, message):
    """The 16-byte CMAC (RFC 4493) of `message`"""
    k1 = _double(encrypt_block(key, bytes(16)))
    k2 = _double(k1)
    n = max(1, (len(message) + 15)//16)
    last = message[16*(n - 1):]
    last = _xor(last, k1) if len(last) == 16 else _xor(last + b"\x80" + bytes(15 - len(last)), k2)
    x = bytes(16)
    for i in range(n - 1):
        x = encrypt_block(key, _xor(x, message[16*i:16*i + 16]))
    return encrypt_block(key, _xor(x, last))

def _ccm_parts(nonce, tag_len):
    L = 15 - len(nonce)
    if not 2 <= L <= 8 or tag_len not in (4, 6, 8, 10, 12, 14, 16):
        raise ValueError(_s.ccm_a_nonce_of_7_to())
    return L

def _ccm_mac(key, nonce, data, aad, tag_len, L):
    flags = (64 if aad else 0) | (((tag_len - 2)//2) << 3) | (L - 1)
    block = bytes([flags]) + bytes(nonce) + len(data).to_bytes(L, "big")
    if aad:
        n = len(aad)
        head = n.to_bytes(2, "big") if n < 0xFF00 else (b"\xff\xfe" + n.to_bytes(4, "big") if n < 1 << 32 else b"\xff\xff" + n.to_bytes(8, "big"))
        a = head + bytes(aad)
        block += a + bytes(-len(a) % 16)
    block += bytes(data) + bytes(-len(data) % 16)
    x = bytes(16)
    for i in range(0, len(block), 16):
        x = encrypt_block(key, _xor(x, block[i:i + 16]))
    return x[:tag_len]

def _ccm_counter(nonce, L, i):
    return bytes([L - 1]) + bytes(nonce) + i.to_bytes(L, "big")

def ccm_encrypt(key, nonce, data, aad=b"", tag_len=8):
    """Ciphertext followed by the authentication tag (`tag_len` bytes)"""
    L = _ccm_parts(nonce, tag_len)
    tag = _ccm_mac(key, nonce, data, aad, tag_len, L)
    s0 = encrypt_block(key, _ccm_counter(nonce, L, 0))
    return ctr(key, _ccm_counter(nonce, L, 1), bytes(data)) + _xor(tag, s0)

def ccm_decrypt(key, nonce, data, aad=b"", tag_len=8):
    """The plaintext of ciphertext and tag, or None where the tag does not check"""
    L = _ccm_parts(nonce, tag_len)
    if len(data) < tag_len:
        return None
    body, sent = bytes(data[:-tag_len]), bytes(data[-tag_len:])
    plain = ctr(key, _ccm_counter(nonce, L, 1), body)
    tag = _xor(sent, encrypt_block(key, _ccm_counter(nonce, L, 0)))
    return plain if _ccm_mac(key, nonce, plain, aad, tag_len, L) == tag else None
