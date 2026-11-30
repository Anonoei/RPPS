"""LZS: LZ77 over a 2048 byte window with fixed codes (ANSI X3.241-1994's format, as RFC 1967, 1974, 2395 and 3943
repeat it): a bit stream of literals ("0", a byte) and copies ("1", an offset, a length), ended by an end marker and
zeros to a whole byte

    offset  "1" and 7 bits (1 to 127), or "0" and 11 bits (up to 2047), back from the next byte
    length  00, 01, 10: 2, 3, 4; 1100, 1101, 1110: 5, 6, 7; else 1111 and 4 bits: 8 to 22, each further 1111 adding 15
    end     110000000 (a 7 bit offset of 0)

A history is the bytes before the data, which copies may reach into: what a link keeps between packets."""

WINDOW = 2047 # The farthest back a copy reaches

def decompress(data, history=b"", limit=65536):
    """(the bytes, why they could not be had or None): "truncated" (no end marker), "corrupt" (a copy from before the
    history), "too large" (more than `limit` bytes). Bytes after the end marker are padding"""
    bits = bin(int.from_bytes(b"\x01" + bytes(data), "big"))[3:]
    n, at = len(bits), 0
    out = bytearray(history[-WINDOW:])
    base = len(out)
    def take(k):
        nonlocal at
        if at + k > n:
            raise EOFError
        at += k
        return int(bits[at - k:at], 2)
    try:
        while True:
            if not take(1):
                out.append(take(8))
            else:
                if take(1):
                    offset = take(7)
                    if not offset:
                        return bytes(out[base:]), None
                else:
                    offset = take(11)
                length = take(2) + 2
                if length == 5:
                    low = take(2)
                    if low < 3:
                        length = 5 + low
                    else:
                        length = 8
                        while True:
                            more = take(4)
                            length += more
                            if more != 15 or length > limit:
                                break
                if not 0 < offset <= len(out):
                    return None, "corrupt"
                if len(out) - base + length > limit:
                    return None, "too large"
                start = len(out) - offset
                if length <= offset:
                    out += out[start:start + length]
                else: # The copy runs into itself: the last `offset` bytes over and over
                    piece = bytes(out[start:])
                    out += (piece*(length//offset + 1))[:length]
            if len(out) - base > limit:
                return None, "too large"
    except EOFError:
        return None, "truncated"

def _length(n):
    if n < 5:
        return format(n - 2, "02b")
    if n < 8:
        return "11" + format(n - 5, "02b")
    q, r = divmod(n - 8, 15)
    return "1111" + "1111"*q + format(r, "04b")

def compress(data, history=b"", tries=32):
    """The compressed bytes of `data`, copies reaching into `history` (greedy: the longest of the last `tries` places a
    byte pair was seen)"""
    buf = bytes(history[-WINDOW:]) + bytes(data)
    base, n = len(buf) - len(data), len(buf)
    seen = {}
    for i in range(max(0, base - 1)):
        seen.setdefault(buf[i:i + 2], []).append(i)
    if base: # (the pair across the history's end is known once the data is)
        seen.setdefault(buf[base - 1:base + 1], []).append(base - 1)
    out, i = [], base
    while i < n:
        best, where = 1, 0
        places = seen.get(buf[i:i + 2], ()) if i + 1 < n else ()
        for j in reversed(places[-tries:]):
            if i - j > WINDOW:
                break
            k = 2
            while i + k < n and buf[j + k] == buf[i + k]:
                k += 1
            if k > best:
                best, where = k, i - j
        if best < 2:
            out.append("0" + format(buf[i], "08b"))
            best = 1
        else:
            out.append(("11" + format(where, "07b") if where < 128 else "10" + format(where, "011b")) + _length(best))
        for k in range(i, min(i + best, n - 1)):
            seen.setdefault(buf[k:k + 2], []).append(k)
        i += best
    out.append("110000000")
    s = "".join(out)
    s += "0"*(-len(s) % 8)
    return int(s, 2).to_bytes(len(s)//8, "big")
