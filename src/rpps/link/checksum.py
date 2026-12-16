"""Checksums that are not CRCs: sums, ones' complement (Internet), Fletcher, Adler, XOR (LRC), parity, LFSR digests

    {"base": "crc", "type": "checksum", "algorithm": "internet",   sum | internet | fletcher | adler | xor | parity | lfsr
     "width": 16,                                                   bits of the value (sum, xor: 8, 16 or 32; a sum
                                                                    with a `modulus` also any narrower, its field
                                                                    sent in that many bits: DMR's 5, mod 31)
     "word": 16, "endian": "big",                                   sum, xor: the message read as words of this many bits
     "taps": [[0, 1], [1, 2]],                                      parity: one list of message bit positions (first bit sent
                                                                    is 0) per check bit, most significant first; the check
                                                                    bit is their XOR; `width` is their number; any message length
     "modulus": 256,                                                sum, fletcher: the sums are taken mod this (default:
                                                                    sum 2**width; fletcher 2**(width/2) - 1)
     "negate": false,                                               the check bytes that bring the sums over message +
                                                                    checksum to 0 mod the modulus (sum: Intel HEX;
                                                                    fletcher: two check values, see below)
     "xorout": "0x0",                                               XORed onto the value
     "refin": false,                                                the bytes are sent least significant bit first
     "order": "big",                                                the value's bytes as sent after the message
     "digits": "hex",                                               the value sent as text: each of its bytes as two
                                                                    ASCII hex digits, upper case (NMEA 0183's "*47",
                                                                    Modbus ASCII's LRC). Either case is read
     "check": "0x...."}                                             optional: compute(b"123456789"), verified on load

    internet  RFC 1071: the ones' complement of the ones' complement sum of big-endian 16-bit words (a last odd byte
              padded with a zero)
    fletcher  width 16: two sums of bytes mod 255 (value sum2 << 8 | sum1); width 32: of 16-bit words (`endian`) mod 65535.
              `modulus` for others (256: sums that wrap in a byte). With `negate`, the value is not the sums but the two
              check values that make both sums over the message and them 0 (ISO/IEC 8073's checksum): over a message
              with sums c0, c1, first -(c0 + c1) then c1, both mod the modulus (value first << width/2 | second)
              (`crc/fletcher16_mod256`: Orbcomm and Inmarsat-C packets)
    adler     Adler-32 (zlib): sums of bytes mod 65521, value s2 << 16 | s1
    parity    each check bit the XOR of chosen message bits (LoRa's 5-bit header checksum), over a message of any
              number of bits
    lfsr      the digest many battery sensors send: a key register steps once a message bit (a Galois LFSR with the
              generator `poly`, "shift": "right" (default) or "left"), and the key at each 1 is XORed into the value;
              `key` is the register's start. Any number of message bits, in the order sent (rtl_433's lfsr_digest8:
              refin false, shift right)

It has the `crc` interface (width, compute, compute_bits, to_bytes, to_bits, field, syndrome, encode, decode), so it goes
wherever a CRC does: an HDLC or byte-stuffed frame's `fcs`, a link header's `crc` or `fcs`, a composite check's part.
"""
import numpy as np

from ..code.types.code_type import CodeType
from ..errors import ConfigError

ALGORITHMS = ("sum", "internet", "fletcher", "adler", "xor", "parity", "lfsr")

def lfsr_keys(poly, key, width, n, shift="right"):
    """The key register at each of n message bits (uint32)"""
    out = np.empty(n, dtype=np.uint32)
    mask, top = (1 << width) - 1, 1 << (width - 1)
    k = key & mask
    for i in range(n):
        out[i] = k
        if shift == "right":
            k = (k >> 1) ^ (poly if k & 1 else 0)
        else:
            k = ((k << 1) & mask) ^ (poly if k & top else 0)
    return out

class checksum(CodeType):
    def __init__(self, log, algorithm="sum", width=8, word=8, endian="big", negate=False, xorout=0, refin=False,
                 order="big", check=None, name="checksum", modulus=None, taps=None, poly=None, key=None, shift="right",
                 digits=None):
        super().__init__(log, None, 1, 1)
        if (algorithm == "parity") != (taps is not None):
            raise ConfigError(f"{name}: taps go with the parity algorithm, and only with it")
        if algorithm == "parity":
            taps = [[int(i) for i in t] for t in taps]
            if not taps or any(i < 0 for t in taps for i in t):
                raise ConfigError(f"{name}: parity taps are lists of message bit positions, one per check bit")
            width = len(taps)
        if algorithm not in ALGORITHMS:
            raise ConfigError(f"{name}: algorithm is one of {ALGORITHMS}, not {algorithm!r}")
        if (algorithm == "lfsr") != (poly is not None and key is not None):
            raise ConfigError(f"{name}: poly and key go with the lfsr algorithm, which needs both")
        if algorithm == "lfsr" and (not 1 <= width <= 32 or shift not in ("right", "left")):
            raise ConfigError(f"{name}: an lfsr digest is 1 to 32 bits wide, shifting right or left")
        self.poly, self.key, self.shift = poly, key, shift
        if algorithm == "internet":
            width, word = 16, 16
        elif algorithm == "adler":
            width = 32
        elif algorithm == "fletcher" and width not in (16, 32):
            raise ConfigError(f"{name}: Fletcher is 16 or 32 bits wide, not {width}")
        narrow = algorithm == "sum" and modulus is not None and 1 <= width <= 32 # (a field of any width)
        if algorithm in ("sum", "xor") and (width not in (8, 16, 32) and not narrow or word not in (8, 16, 32)):
            raise ConfigError(f"{name}: width and word are 8, 16 or 32 bits")
        if endian not in ("big", "little") or order not in ("big", "little"):
            raise ConfigError(f"{name}: endian and order are big or little")
        top = 1 << (width//2 if algorithm == "fletcher" else width) # (what a sum can hold)
        if modulus is None:
            modulus = top - 1 if algorithm == "fletcher" else top
        elif algorithm not in ("sum", "fletcher"):
            raise ConfigError(f"{name}: a modulus goes with sum or fletcher, not {algorithm}")
        elif not 2 <= modulus <= top:
            raise ConfigError(f"{name}: the modulus is 2 to {top}, not {modulus}")
        self.modulus = modulus
        self.algorithm, self.width, self.word, self.endian, self.negate = algorithm, width, word, endian, negate
        self.xorout, self.refin, self.order = xorout, refin, order
        self.taps = taps
        self.mask = (1 << width) - 1
        if digits is not None and (digits != "hex" or width % 8 or algorithm in ("parity", "lfsr")):
            raise ConfigError(f"{name}: digits is \"hex\", for a checksum of whole bytes, not {digits!r} with "
                              f"{algorithm} of {width} bits")
        self.digits = digits
        self.value_width = width
        if digits:
            self.width = 2*width # (as sent: what a frame or header leaves for it)
        self.check = check
        if check is not None and self.compute(b"123456789") != check:
            raise ValueError(f"{name}: checksum fails its check value: {self.compute(b'123456789'):#x} != {check:#x}")

    def _words(self, data, bits):
        n = bits//8
        data = bytes(data) + bytes(-len(data) % n) # a last part word padded with zeros
        return [int.from_bytes(data[i:i + n], self.endian) for i in range(0, len(data), n)]

    def _sum(self, data):
        v = sum(self._words(data, self.word)) % self.modulus
        return -v % self.modulus if self.negate else v

    def _xor(self, data):
        v = 0
        for w in self._words(data, self.word):
            v ^= w
        return v & self.mask

    def _internet(self, data):
        s = sum(int.from_bytes(data[i:i + 2].ljust(2, b"\0"), "big") for i in range(0, len(data), 2))
        while s >> 16:
            s = (s & 0xFFFF) + (s >> 16)
        return ~s & 0xFFFF

    def _fletcher(self, data):
        half, mod = self.value_width//2, self.modulus
        s1 = s2 = 0
        for w in (data if half == 8 else self._words(data, 16)):
            s1 = (s1 + w) % mod
            s2 = (s2 + s1) % mod
        if self.negate: # The two check values that bring both sums to 0
            s1, s2 = s2, -(s1 + s2) % mod
        return s2 << half | s1

    def _adler(self, data):
        s1, s2 = 1, 0
        for b in data:
            s1 = (s1 + b) % 65521
            s2 = (s2 + s1) % 65521
        return s2 << 16 | s1

    def compute(self, data):
        """The checksum of bytes"""
        data = bytes(data)
        if self.algorithm in ("parity", "lfsr"):
            return self.compute_bits(np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little" if self.refin else "big"))
        return (getattr(self, "_" + self.algorithm)(data) ^ self.xorout) & self.mask

    def compute_bits(self, bits):
        """The checksum of a bit stream in the order sent: whole bytes, each least significant bit first with `refin`"""
        bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
        if self.algorithm == "parity": # (bit positions: no bytes)
            v = 0
            for t in self.taps:
                v = v << 1 | (int(np.bitwise_xor.reduce(bits[[i for i in t if i < len(bits)]])) if any(i < len(bits) for i in t) else 0)
            return (v ^ self.xorout) & self.mask
        if self.algorithm == "lfsr":
            keys = lfsr_keys(self.poly, self.key, self.width, len(bits), self.shift)
            v = int(np.bitwise_xor.reduce(keys[bits.astype(bool)])) if bits.any() else 0
            return (v ^ self.xorout) & self.mask
        if len(bits) % 8:
            raise ValueError(f"{len(bits)} bits: a checksum is over whole bytes")
        return self.compute(np.packbits(bits, bitorder="little" if self.refin else "big").tobytes())

    def to_bytes(self, value):
        b = int(value).to_bytes(-(-self.value_width//8), self.order)
        return b.hex().upper().encode() if self.digits else b

    def to_bits(self, value):
        if self.width % 8: # A narrow sum: its bits, most significant first (least with `refin`)
            at = np.arange(self.width) if self.refin else np.arange(self.width - 1, -1, -1)
            return ((int(value) >> at) & 1).astype(bool)
        return np.unpackbits(np.frombuffer(self.to_bytes(value), np.uint8), bitorder="little" if self.refin else "big").astype(bool)

    def from_bits(self, bits):
        if self.width % 8:
            at = range(self.width) if self.refin else range(self.width - 1, -1, -1)
            return sum(int(b) << i for b, i in zip(np.asarray(bits, dtype=np.uint8), at))
        b = np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little" if self.refin else "big").tobytes()
        if self.digits:
            if not all(c in b"0123456789abcdefABCDEF" for c in b):
                return -1 # (no value: the check fails)
            b = bytes.fromhex(b.decode())
        return int.from_bytes(b, self.order)

    def _cut(self, bits):
        bits = np.asarray(bits).astype(np.uint8).reshape(-1)
        if len(bits) < self.width:
            raise ValueError(f"{len(bits)} bits: shorter than the {self.width}-bit checksum")
        return bits[:-self.width], bits[-self.width:]

    def field(self, bits, mask=0):
        return self.to_bits(self.compute_bits(bits) ^ mask)

    def encode(self, bits, mask=0):
        bits = np.asarray(bits).astype(bool).reshape(-1)
        return np.concatenate((bits, self.field(bits, mask)))

    def syndrome(self, bits, mask=0):
        msg, field = self._cut(bits)
        return self.from_bits(field) ^ self.compute_bits(msg) ^ mask

    def _decode(self, bits, mask=0):
        msg, _ = self._cut(bits)
        return msg.astype(bool), np.array([0 if self.syndrome(bits, mask) == 0 else -1])
