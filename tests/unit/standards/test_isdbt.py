"""ISDB-T (ARIB STD-B31 V2.2-E1): the profiles isdbt/native and isdbt/auto against a transmitter written here from the clauses (the
tables copied from the standard's text again, not read from the definitions), the tables' own arithmetic, the TMCC code
and the block cut

Not verified: real signals. The tables of mode 2 (3-13 to 3-15) agree with the standard's text (checked 2026-12-12)."""
import functools

import numpy as np
import pytest

import rpps as rp

# Table 3-13: where each rotated carrier of a segment goes (modes 1 and 3)
RANDOM = {
    1: """
        80 93 63 92 94 55 17 81 6 51 9 85 89 65 52 15 73 66 46 71 12 70 18 13 95 34 1 38 78 59 91 64 0 28 11 4 45 35
        16 7 48 22 23 77 56 19 8 36 39 61 21 3 26 69 67 20 74 86 72 25 31 5 49 42 54 87 43 60 29 2 76 84 83 40 14 79
        27 57 44 37 30 68 47 88 75 41 90 10 33 32 62 50 58 82 53 24
    """,
    3: """
        62 13 371 11 285 336 365 220 226 92 56 46 120 175 298 352 172 235 53 164 368 187 125 82 5 45 173 258 135 182
        141 273 126 264 286 88 233 61 249 367 310 179 155 57 123 208 14 227 100 311 205 79 184 185 328 77 115 277 112
        20 199 178 143 152 215 204 139 234 358 192 309 183 81 129 256 314 101 43 97 324 142 157 90 214 102 29 303 363
        261 31 22 52 305 301 293 177 116 296 85 196 191 114 58 198 16 167 145 119 245 113 295 193 232 17 108 283 246
        64 237 189 128 373 302 320 239 335 356 39 347 351 73 158 276 243 99 38 287 3 330 153 315 117 289 213 210 149
        383 337 339 151 241 321 217 30 334 161 322 49 176 359 12 346 60 28 229 265 288 225 382 59 181 170 319 341 86
        251 133 344 361 109 44 369 268 257 323 55 317 381 121 360 260 275 190 19 63 18 248 9 240 211 150 230 332 231
        71 255 350 355 83 87 154 218 138 269 348 130 160 278 377 216 236 308 223 254 25 98 300 201 137 219 36 325 124
        66 353 169 21 35 107 50 106 333 326 262 252 271 263 372 136 0 366 206 159 122 188 6 284 96 26 200 197 186 345
        340 349 103 84 228 212 2 67 318 1 74 342 166 194 33 68 267 111 118 140 195 105 202 291 259 23 171 65 281 24
        165 8 94 222 331 34 238 364 376 266 89 80 253 163 280 247 4 362 379 290 279 54 78 180 72 316 282 131 207 343
        370 306 221 132 7 148 299 168 224 48 47 357 313 75 104 70 147 40 110 374 69 146 37 375 354 174 41 32 304 307
        312 15 272 134 242 203 209 380 162 297 327 10 93 42 250 156 338 292 144 378 294 329 127 270 76 95 91 244 274
        27 51
    """,
}
# Tables 3-14 (differential segments) and 3-15 (coherent): carriers within a segment, a row each, segments 11 9 7 5 3 1 0 2 4 6 8 10 12
CARRIERS = {
    (1, "coh"): {
        "AC1_1": "10 53 61 11 20 74 35 76 4 40 8 7 98",
        "AC1_2": "28 83 100 101 40 100 79 97 89 89 64 89 101",
        "TMCC1": "70 25 17 86 44 47 49 31 83 61 85 101 23",
    },
    (1, "diff"): {
        "AC1_1": "10 53 61 11 20 74 35 76 4 40 8 7 98",
        "AC1_2": "28 83 100 101 40 100 79 97 89 89 64 89 101",
        "AC2_1": "3 3 29 28 23 30 3 5 13 72 36 25 10",
        "AC2_2": "45 15 41 45 63 81 72 18 93 95 48 30 30",
        "AC2_3": "59 40 84 81 85 92 85 57 98 100 52 42 55",
        "AC2_4": "77 58 93 91 105 103 89 92 102 105 74 104 81",
        "TMCC1": "13 25 4 36 10 7 49 31 16 5 78 34 23",
        "TMCC2": "50 63 7 48 28 25 61 39 30 10 82 48 37",
        "TMCC3": "70 73 17 55 44 47 96 47 37 21 85 54 51",
        "TMCC4": "83 80 51 59 47 60 99 65 74 44 98 70 68",
        "TMCC5": "87 93 71 86 54 87 104 72 83 61 102 101 105",
    },
    (3, "coh"): {
        "AC1_1": "10 20 4 98 11 76 7 61 35 8 53 74 40",
        "AC1_2": "28 40 89 101 101 97 89 100 79 64 83 100 89",
        "AC1_3": "161 182 148 118 128 112 206 119 184 115 169 143 116",
        "AC1_4": "191 208 197 136 148 197 209 209 205 197 208 187 172",
        "AC1_5": "277 251 224 269 290 256 226 236 220 314 227 292 223",
        "AC1_6": "316 295 280 299 316 305 244 256 305 317 317 313 305",
        "AC1_7": "335 400 331 385 359 332 377 398 364 334 344 328 422",
        "AC1_8": "425 421 413 424 403 388 407 424 413 352 364 413 425",
        "TMCC1": "70 44 83 23 86 31 101 17 49 85 25 47 61",
        "TMCC2": "133 155 169 178 152 191 131 194 139 209 125 157 193",
        "TMCC3": "233 265 301 241 263 277 286 260 299 239 302 247 317",
        "TMCC4": "410 355 425 341 373 409 349 371 385 394 368 407 347",
    },
    (3, "diff"): {
        "AC1_1": "10 20 4 98 11 76 7 61 35 8 53 74 40",
        "AC1_2": "28 40 89 101 101 97 89 100 79 64 83 100 89",
        "AC1_3": "161 182 148 118 128 112 206 119 184 115 169 143 116",
        "AC1_4": "191 208 197 136 148 197 209 209 205 197 208 187 172",
        "AC1_5": "277 251 224 269 290 256 226 236 220 314 227 292 223",
        "AC1_6": "316 295 280 299 316 305 244 256 305 317 317 313 305",
        "AC1_7": "335 400 331 385 359 332 377 398 364 334 344 328 422",
        "AC1_8": "425 421 413 424 403 388 407 424 413 352 364 413 425",
        "AC2_1": "3 23 13 10 28 5 25 29 3 36 3 30 72",
        "AC2_2": "45 63 93 30 45 18 30 41 72 48 15 81 95",
        "AC2_3": "59 85 98 55 81 57 42 84 85 52 40 92 100",
        "AC2_4": "77 105 102 81 91 92 104 93 89 74 58 103 105",
        "AC2_5": "108 108 108 108 108 108 108 108 108 108 108 108 108",
        "AC2_6": "111 138 180 111 131 121 118 136 113 133 137 111 144",
        "AC2_7": "123 189 203 153 171 201 138 153 126 138 149 180 156",
        "AC2_8": "148 200 208 167 193 206 163 189 165 150 192 193 160",
        "AC2_9": "166 211 213 185 213 210 189 199 200 212 201 197 182",
        "AC2_10": "216 216 216 216 216 216 216 216 216 216 216 216 216",
        "AC2_11": "245 219 252 219 246 288 219 239 229 226 244 221 241",
        "AC2_12": "257 288 264 231 297 311 261 279 309 246 261 234 246",
        "AC2_13": "300 301 268 256 308 316 275 301 314 271 297 273 258",
        "AC2_14": "309 305 290 274 319 321 293 321 318 297 307 308 320",
        "AC2_15": "324 324 324 324 324 324 324 324 324 324 324 324 324",
        "AC2_16": "352 329 349 353 327 360 327 354 396 327 347 337 334",
        "AC2_17": "369 342 354 365 396 372 339 405 419 369 387 417 354",
        "AC2_18": "405 381 366 408 409 376 364 416 424 383 409 422 379",
        "AC2_19": "415 416 428 417 413 398 382 427 429 401 429 426 405",
        "TMCC1": "13 10 16 23 36 31 34 4 49 78 25 7 5",
        "TMCC2": "50 28 30 37 48 39 48 7 61 82 63 25 10",
        "TMCC3": "70 44 37 51 55 47 54 17 96 85 73 47 21",
        "TMCC4": "83 47 74 68 59 65 70 51 99 98 80 60 44",
        "TMCC5": "87 54 83 105 86 72 101 71 104 102 93 87 61",
        "TMCC6": "133 115 113 121 118 124 131 144 139 142 112 157 186",
        "TMCC7": "171 133 118 158 136 138 145 156 147 156 115 169 190",
        "TMCC8": "181 155 129 178 152 145 159 163 155 162 125 204 193",
        "TMCC9": "188 168 152 191 155 182 176 167 173 178 159 207 206",
        "TMCC10": "201 195 169 195 162 191 213 194 180 209 179 212 210",
        "TMCC11": "220 265 294 241 223 221 229 226 232 239 252 247 250",
        "TMCC12": "223 277 298 279 241 226 266 244 246 253 264 255 264",
        "TMCC13": "233 312 301 289 263 237 286 260 253 267 271 263 270",
        "TMCC14": "267 315 314 296 276 260 299 263 290 284 275 281 286",
        "TMCC15": "287 320 318 309 303 277 303 270 299 321 302 288 317",
        "TMCC16": "360 355 358 328 373 402 349 331 329 337 334 340 347",
        "TMCC17": "372 363 372 331 385 406 387 349 334 374 352 354 361",
        "TMCC18": "379 371 378 341 420 409 397 371 345 394 368 361 375",
        "TMCC19": "383 389 394 375 423 422 404 384 368 407 371 398 392",
        "TMCC20": "410 396 425 395 428 426 417 411 385 411 378 407 429",
    },
}
# Table 3-16: the pilot register at each segment's first carrier, segments 11 9 .. 12, modes 1, 2, 3
SP_START = """
    11111111111 11111111111 11111111111
    11011001111 01101011110 11011100101
    01101011110 11011100101 10010100000
    01000101110 11001000010 01110001001
    11011100101 10010100000 00100011001
    00101111010 00001011000 11100110110
    11001000010 01110001001 00100001011
    00010000100 00000100100 11100111101
    10010100000 00100011001 01101010011
    11110110000 01100111001 10111010010
    00001011000 11100110110 01100010010
    10100100111 00101010001 11110100101
    01110001001 00100001011 00010011100
"""

ORDER = [11, 9, 7, 5, 3, 1, 0, 2, 4, 6, 8, 10, 12] # Fig. 3-32: the segments in frequency order
SYNC = ["0011010111101110", "1100101000010001"] # 3.15.4
FS = 2048e6/252

def table_w(n):
    """3.13.1, fig. 3-31: x^11 + x^9 + 1, all ones at the lowest carrier; `n` outputs and the register at each"""
    reg, out, states = [1]*11, [], []
    for _ in range(n):
        states.append("".join(map(str, reg)))
        out.append(reg[10])
        reg = [reg[8] ^ reg[10]] + reg[:10]
    return np.array(out), states

def random_table(mode):
    return np.array(RANDOM[mode].split(), int)

def carriers(mode, kind, position):
    """(AC carriers, TMCC carriers) within the segment at a frequency position"""
    t = CARRIERS[mode, kind]
    ac = [int(v.split()[position]) for k, v in t.items() if k.startswith("AC")]
    tm = [int(v.split()[position]) for k, v in t.items() if k.startswith("TMCC")]
    return ac, tm

# ---- 3.3 - 3.8: packets to coded bits

def gf_tables():
    exp, log, x = [0]*512, [0]*256, 1
    for i in range(255):
        exp[i] = exp[i + 255] = x
        log[x] = i
        x = (x << 1) ^ (0x11D if x & 0x80 else 0)
    return exp, log

def rs_parity(msg):
    """3.3: RS(204,188), g(x) = (x - a^0) .. (x - a^15) over x^8 + x^4 + x^3 + x^2 + 1"""
    exp, log = gf_tables()
    mul = lambda a, b: 0 if not a or not b else exp[log[a] + log[b]]
    g = [1]
    for i in range(16):
        g = [a ^ mul(b, exp[i]) for a, b in zip(g + [0], [0] + g)]
    rem = [0]*16
    for byte in msg:
        f = int(byte) ^ rem[0]
        rem = [r ^ mul(f, c) for r, c in zip(rem[1:] + [0], g[1:])]
    return rem

def dispersal(n):
    """3.5: the PRBS from "100101010000000", a byte at a time"""
    reg, out = [int(c) for c in "100101010000000"], np.zeros(n, np.uint8)
    for i in range(n):
        for _ in range(8):
            bit = reg[13] ^ reg[14]
            out[i] = (out[i] << 1) | bit
            reg = [bit] + reg[:14]
    return out

PUNCTURE = {0: ("1", "1"), 1: ("10", "11"), 2: ("101", "110"), 3: ("10101", "11010"), 4: ("1000101", "1111010")}
RATE = {0: (1, 2), 1: (2, 3), 2: (3, 4), 3: (5, 6), 4: (7, 8)}

def convolve(bits, rate):
    """3.8: G1 = 171, G2 = 133, the newest bit first; table 3-8's punctured sequence"""
    taps = [np.array([int(c) for c in f"{g:07b}"]) for g in (0o171, 0o133)]
    x, y = (np.convolve(bits, t)[:len(bits)] % 2 for t in taps)
    px, py = PUNCTURE[rate]
    keep = np.array([[int(px[i]), int(py[i])] for i in range(len(px))], bool)
    return np.stack((x, y), 1)[np.resize(keep, (len(bits), 2))]

def noise_bits(rng, n):
    """What the delay lines hold before the first packet: random, as a station on the air long before"""
    return rng.integers(0, 2, n).astype(np.uint8)

def delayed(x, delays, rng, top):
    """Item i of x goes `delays[i % len(delays)]` of its own branch's turns late (random values under `top` before)"""
    out = np.empty_like(x)
    n = len(delays)
    for j, d in enumerate(delays):
        line = x[j::n]
        out[j::n] = np.concatenate((rng.integers(0, top, d).astype(x.dtype), line))[:len(line)]
    return out

def layer_bits(packets, layer, nc, frames, rng):
    """3.4 - 3.9.2: a layer's TS packets (frames, N, 188) -> the coded bits as the mapper takes them"""
    segs, mod, rate, _ = layer
    v = {0: 2, 1: 2, 2: 4, 3: 6}[mod]
    num, den = RATE[rate]
    n = packets.shape[1]
    assert n == segs*(nc//8)*v*num//den
    flat = packets.reshape(-1, 188)
    full = np.array([list(p) + rs_parity(p) for p in flat], np.uint8).reshape(-1)
    # 3.4: from the byte after a sync byte to the next sync byte (the last: the next frame's first, a sync byte anyway)
    stream = np.concatenate((full[1:], [0x47])).astype(np.uint8)
    mask = dispersal(n*204)
    mask[203::204] = 0
    stream ^= np.tile(mask, frames)
    # 3.6: N - 11 packets of delay, 3.7: the 12 x 17 interleaver, its path 0 on the byte after a sync byte
    stream = np.concatenate((rng.integers(0, 256, (n - 11)*204).astype(np.uint8), stream))[:len(stream)]
    stream = delayed(stream, [17*j for j in range(12)], rng, 256)
    coded = convolve(np.unpackbits(stream), rate).astype(np.uint8)
    # 3.9.2, table 3-9, then 3.9.3's bit delays
    adjust = {2: 384, 4: 768, 6: 1152}[v]*(nc//96)*segs - {2: 240, 4: 480, 6: 720}[v]
    coded = np.concatenate((noise_bits(rng, adjust), coded))[:len(coded)]
    return delayed(coded, [j*120//(v - 1) for j in range(v)], rng, 2)

def mapping(bits, mod):
    """3.9.3, figures 3-13, 3-15, 3-17, 3-19; table 3-11. DQPSK: the phase changes of table 3-10"""
    if mod == 0:
        b = bits.reshape(-1, 2)
        return np.exp(1j*np.pi/4*np.array([1, -1, 3, -3])[2*b[:, 0] + b[:, 1]])
    v = {1: 2, 2: 4, 3: 6}[mod]
    b = bits.reshape(-1, v).astype(int)
    axis = []
    for a in (0, 1):
        sign = 1 - 2*b[:, a]
        if v == 2:
            level = 1
        elif v == 4:
            level = np.where(b[:, a + 2], 1, 3)
        else:
            level = np.array([7, 5, 1, 3])[2*b[:, a + 2] + b[:, a + 4]]
        axis.append(sign*level)
    return (axis[0] + 1j*axis[1])/np.sqrt({2: 2, 4: 10, 6: 42}[v])

# ---- 3.15: TMCC

def tmcc_bits(layers, partial, frame, differential):
    """B1 .. B203 of a frame (B0 is the reference): sync word, segment type, 102 information bits, parity"""
    def info(layer):
        segs, mod, rate, length = layer if layer else (15, 7, 7, 7)
        return f"{mod:03b}{rate:03b}{length:03b}{segs:04b}"
    current = "".join(info(l) for l in (list(layers) + [None]*3)[:3])
    text = "00" + "1111" + "0" + f"{int(partial)}" + current + f"{int(partial)}" + current + "111" + "1"*12
    assert len(text) == 102
    g = sum(1 << e for e in (82, 77, 76, 71, 67, 66, 56, 52, 48, 40, 36, 34, 24, 22, 18, 10, 4, 0))
    r = int(text, 2) << 82 # (the 89 leading zeros of the (273,191) code change nothing)
    while r.bit_length() > 82:
        r ^= g << (r.bit_length() - 83)
    bits = SYNC[frame % 2] + ("111" if differential else "000") + text + f"{r:082b}"
    return np.array([int(c) for c in bits])

# ---- 3.9.5 - 3.14: cells to samples

def frequency_interleave(cells, mode, portions):
    """3.11.2: one symbol's data segments (13, nc) -> the same after inter-segment, rotation and randomizing"""
    nc = cells.shape[1]
    table = random_table(mode)
    out = np.empty_like(cells)
    for first, count in portions:
        s = cells[first:first + count].reshape(-1)
        for k in range(count): # fig. 3-26: segment k holds S_k, S_(n+k), ...
            inter = s[k::count]
            n = first + k
            rotated = inter[(np.arange(nc) + n) % nc] # fig. 3-27
            out[n, table] = rotated # table 3-13: before -> after
    return out

def transmit(mode, guard, layers, frames, partial=True, nd=0, pd=False, seed=1):
    """(samples at FS, the packets sent per layer (frames, N, 188)). layers: (segments, modulation, rate, I code)"""
    rng = np.random.default_rng(seed)
    q = 1 << (mode - 1)
    nc, cn, n_fft = 96*q, 108*q, 2048*q
    lengths = [[0, 4, 8, 16], [0, 2, 4, 8], [0, 1, 2, 4]][mode - 1]
    adjust = {1: {0: 0, 4: 28, 8: 56, 16: 112}, 2: {0: 0, 2: 14, 4: 28, 8: 56},
              3: {0: 0, 1: 109, 2: 14, 4: 28}}[mode] # table 3-12
    packets, cells = [], []
    for layer in layers:
        segs, mod, rate, code = layer
        v = {0: 2, 1: 2, 2: 4, 3: 6}[mod]
        n = segs*(nc//8)*v*RATE[rate][0]//RATE[rate][1]
        p = rng.integers(0, 256, (frames, n, 188), dtype=np.uint8)
        p[:, :, 0] = 0x47
        packets.append(p)
        c = mapping(layer_bits(p, layer, nc, frames, rng), mod).reshape(204*frames, segs*nc)
        if mod == 0: # 3.9.3.1: each data carrier's phase turns from its symbol before
            c = np.cumprod(c, axis=0)
        I = lengths[code]
        # 3.11.1: the delay adjustment (symbols), then carrier i of a segment I*m(i) symbols late
        pre = adjust[I]
        noise = lambda rows: mapping(noise_bits(rng, rows*segs*nc*max(v, 2)), mod).reshape(rows, segs*nc)
        c = np.concatenate((noise(pre), c))[:204*frames]
        late = np.array([I*((i % nc)*5 % 96) for i in range(segs*nc)])
        out = noise(len(c))
        for d in np.unique(late):
            at = np.flatnonzero(late == d)
            out[d:, at] = c[:len(c) - d, at]
        cells.append(out)
    data = np.concatenate(cells, axis=1).reshape(204*frames, 13, nc)
    is_diff = [(partial and pd and s == 0) or (partial and 1 <= s <= nd) or (not partial and s < nd) for s in range(13)]
    p = 1 if partial else 0
    portions = [(a, b) for a, b in ((0, p), (p, nd), (p + nd, 13 - p - nd)) if b]
    K = 13*cn + 1
    w, _ = table_w(K)
    bpsk = (4/3)*(1 - 2.0*w)
    tmcc = [tmcc_bits(layers, partial, f, any(is_diff)) for f in range(frames)]
    grid = np.zeros((204*frames, K), complex)
    ac_state = {}
    for l in range(204*frames):
        sym = frequency_interleave(data[l], mode, portions)
        f, j = divmod(l, 204)
        for pos, s in enumerate(ORDER):
            diff = is_diff[s]
            ac, tm = carriers(mode, "diff" if diff else "coh", pos)
            used = set()
            for c in ac: # 3.16: DBPSK of random bits from the frame's first symbol
                k = pos*cn + c
                ac_state[k] = bpsk[k] if j == 0 else ac_state[k]*(1 - 2*rng.integers(0, 2))
                grid[l, k] = ac_state[k]
                used.add(c)
            for c in tm: # 3.13.3: B'0 = W, B'k = B'(k-1) xor Bk
                k = pos*cn + c
                grid[l, k] = bpsk[k]*(1 - 2*(tmcc[f][:j].sum() % 2))
                used.add(c)
            if diff:
                grid[l, pos*cn] = bpsk[pos*cn]
                used.add(0)
            else:
                for c in range(3*(j % 4), cn, 12):
                    grid[l, pos*cn + c] = bpsk[pos*cn + c]
                    used.add(c)
            free = [c for c in range(cn) if c not in used]
            assert len(free) == nc
            grid[l, pos*cn + np.array(free)] = sym[s]
    grid[:, K - 1] = bpsk[K - 1] # 3.14: the continual pilot at the top
    kc = (K - 1)//2
    bins = (np.arange(K) - kc) % n_fft
    spectrum = np.zeros((len(grid), n_fft), complex)
    spectrum[:, bins] = grid
    t = np.fft.ifft(spectrum, axis=1)*(n_fft/np.sqrt(K))
    cp = n_fft//guard
    x = np.concatenate((t[:, -cp:], t), axis=1).reshape(-1)
    return x.astype(np.complex64), packets

# ---- tests

def channel(x, cut, cfo, snr, mode, echo=0.0, seed=2):
    """From sample `cut`, an echo, a carrier offset of `cfo` subcarriers, noise"""
    rng = np.random.default_rng(seed)
    y = x[cut:].astype(complex)
    if echo:
        y[23:] += echo*y[:-23].copy()
    n_fft = 2048 << (mode - 1)
    y = y*np.exp(2j*np.pi*cfo*np.arange(len(y))/n_fft)
    power = np.mean(np.abs(y)**2)*10**(-snr/10)
    y += np.sqrt(power/2)*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))
    return y.astype(np.complex64)

def receive(y, sizes=(1 << 18,), profile="isdbt/native", **params):
    """The messages of the profile on the samples, in blocks of the sizes in turn"""
    run = rp.profile.load(profile, **params).rx()
    stream, at, k, messages = None, 0, 0, []
    while at < len(y):
        n = sizes[k % len(sizes)]
        block = rp.Data(y[at:at + n], Fs=FS, flush=at + n >= len(y), stream=stream)
        stream, at, k = block.stream, at + n, k + 1
        run(block)
        messages += run.take_messages()
    return messages

def frame_cut(mode, guard, frames):
    return int(frames*204*(2048 << (mode - 1))*(1 + 1/guard))

def packets_of(messages, kind):
    return [bytes(m.payload) for m in messages if m.kind == kind and m.crc_ok]

def check_layer(messages, name, sent, least):
    """The good packets of a layer are a run of those sent, in order, at least `least` of them"""
    got = packets_of(messages, name)
    assert len(got) >= least, (name, len(got), least)
    flat = [bytes(p) for p in sent.reshape(-1, 188)]
    first = flat.index(got[0])
    assert got == flat[first:first + len(got)], name

# ---- the tables

def test_pilot_register_and_sequence():
    """Table 3-16 (every segment's register in every mode) and the sequence definition"""
    start = np.array(SP_START.split()).reshape(13, 3)
    w, states = table_w(13*432 + 1)
    for mode in (1, 2, 3):
        cn = 108 << (mode - 1)
        for position in range(13):
            assert states[position*cn] == start[position, mode - 1], (mode, position)
    ours = rp.sequence.load("recurrence/dvbt_pilot").bits(len(w))
    assert np.array_equal(ours, w)
    # Table 3-19: the rightmost carrier is -4/3 in mode 1, +4/3 in modes 2 and 3
    assert [int(w[13*(108 << m)]) for m in range(3)] == [1, 0, 0]

@pytest.mark.parametrize("mode", [1, 2, 3])
def test_segment_maps(mode):
    """96 q data carriers a segment and symbol whatever is differential; the pilot, AC and TMCC carriers"""
    q = 1 << (mode - 1)
    for partial, nd, pd in ((True, 0, False), (True, 3, True), (False, 13, False), (True, 12, False)):
        m = rp.symbol.load_map(f"isdbt/mode{mode}", partial=partial, nd=nd, pd=pd)
        tmcc = rp.symbol.load_map(f"isdbt/mode{mode}", use="tmcc", partial=partial, nd=nd, pd=pd)
        differential = nd + int(partial and pd)
        assert len(tmcc.symbol(20).data) == (13 + 4*differential)*q
        assert not len(tmcc.symbol(19).data)
        for l in range(4):
            data = m.active[m.symbol(l).data] + 702*q
            assert np.array_equal(np.bincount(data//(108*q), minlength=13), np.full(13, 96*q))
        if mode in (1, 3):
            for position, s in enumerate(ORDER):
                diff = (partial and pd and s == 0) or (partial and 1 <= s <= nd) or (not partial and s < nd)
                ac, tm = carriers(mode, "diff" if diff else "coh", position)
                base = position*108*q - 702*q
                got = base + np.array(sorted(tm))
                assert np.isin(got, tmcc.active[tmcc.symbol(100).data]).all()
                c = m.symbol(1)
                reserved = m.active[c.roles == 3]
                assert np.isin(base + np.array(ac + tm), reserved).all()

def test_constellations():
    """3.9.3's figures against the definitions the profile demaps with"""
    for mod, name in ((1, "qpsk"), (2, "16qam"), (3, "64qam")):
        v = 2*mod
        bits = np.array([[(i >> (v - 1 - j)) & 1 for j in range(v)] for i in range(1 << v)], np.uint8).reshape(-1)
        ours = np.asarray((rp.Data(bits.astype(bool)) * rp.symbol.load("qam/dvbt2_" + name)).data)
        assert np.allclose(ours, mapping(bits, mod), atol=1e-6)

@pytest.mark.parametrize("mode", [1, 3])
def test_frequency_interleaver(mode):
    nc = 96 << (mode - 1)
    rng = np.random.default_rng(mode)
    for partial, nd in ((True, 0), (True, 4), (False, 6), (False, 0)):
        p = int(partial)
        portions = [(a, b) for a, b in ((0, p), (p, nd), (p + nd, 13 - p - nd)) if b]
        cells = rng.standard_normal((13, nc)) + 0j
        sent = frequency_interleave(cells, mode, portions)[ORDER].reshape(-1) # (ascending frequency)
        got = rp.Data(sent.astype(np.complex64), flush=True, sps=1) / rp.symbol.Interleave(
            "block/isdbt_frequency", mode=mode, partial=partial, nd=nd)
        assert np.allclose(np.asarray(got.data), cells.reshape(-1), atol=1e-6)

def test_tmcc_code():
    """The difference-set code from every carrier's copy, with 8 of the 184 bits wrong on every one of them and noise"""
    code = rp.code.load("block/ldpc/isdbt_tmcc", m=3)
    rng = np.random.default_rng(4)
    for trial in range(20):
        layers = [(1, 1, trial % 5, 1), (12, 3, 2, 0)]
        word = tmcc_bits(layers, True, trial, False)[19:] # B20 .. B203
        assert len(word) == 184
        sent = np.repeat(word, 3)
        wrong = sent.copy()
        wrong[(rng.choice(184, 8, replace=False)[:, None]*3 + np.arange(3)).reshape(-1)] ^= 1
        llr = (1 - 2.0*wrong)*4 + rng.standard_normal(len(wrong))
        out = np.asarray(code.decoder.decode(llr))
        assert np.array_equal(out[:102], word[:102])

# ---- loopback

@functools.lru_cache(maxsize=4)
def signal(mode, guard, layers, frames, partial=True, nd=0, pd=False):
    return transmit(mode, guard, layers, frames, partial, nd, pd)

TWO = ((1, 1, 1, 1), (12, 3, 2, 0)) # one-segment QPSK 2/3 with I = 4, twelve of 64QAM 3/4

@pytest.mark.kernels
def test_two_layers():
    x, packets = signal(1, 32, TWO, 8)
    y = channel(x, 123456, 5.3, 30, 1, echo=0.25)
    m = receive(y, mode="1", guard="1/32")
    tmcc = [t for t in m if t.kind == "tmcc"]
    assert tmcc and all(t.fields[k] == v for t in tmcc for k, v in
                        {"sys": 0, "partial": 1, "a_segs": 1, "a_mod": 1, "a_rate": 1, "a_i": 1, "b_segs": 12,
                         "b_mod": 3, "b_rate": 2, "b_i": 0, "c_segs": 15}.items())
    n_a, n_b = (p.shape[1] for p in packets)
    check_layer(m, "ts_a", packets[0], n_a) # (I = 4: two more frames of start-up)
    check_layer(m, "ts_b", packets[1], 3*n_b)
    assert not packets_of(m, "ts_c")

@pytest.mark.kernels
def test_block_cuts():
    x, _ = signal(1, 32, TWO, 8)
    y = channel(x, 123456, -2.4, 30, 1)[:frame_cut(1, 32, 5.5)]
    whole = keys(receive(y, sizes=(len(y),), mode="1", guard="1/32")) # (sorted: a call sorts its own)
    assert any(k[1] == "ts_b" and k[2] == "True" for k in whole)
    for sizes in ((100003, 0, 7, 40000), (1 << 20, 4096)):
        assert keys(receive(y, sizes=sizes, mode="1", guard="1/32")) == whole

@pytest.mark.kernels
def test_differential_partial_reception():
    """A DQPSK partial-reception segment before coherent layers, three layers in all"""
    layers = ((1, 0, 0, 0), (3, 2, 3, 1), (9, 1, 4, 0))
    x, packets = signal(1, 16, layers, 7, True, 0, True)
    y = channel(x, 99999, 0.2, 30, 1)
    m = receive(y, mode="1", guard="1/16", partial_differential=True)
    check_layer(m, "ts_a", packets[0], 2*packets[0].shape[1] - 2)
    check_layer(m, "ts_b", packets[1], packets[1].shape[1] - 2)
    check_layer(m, "ts_c", packets[2], 2*packets[2].shape[1] - 12)

@pytest.mark.kernels
def test_differential_segments_without_partial_reception():
    layers = ((4, 0, 1, 0), (9, 2, 0, 0))
    x, packets = signal(1, 8, layers, 6, False, 4, False)
    y = channel(x, 54321, -3.7, 30, 1)
    m = receive(y, mode="1", guard="1/8", partial=False, differential=4)
    for k, name in enumerate(("ts_a", "ts_b")):
        check_layer(m, name, packets[k], packets[k].shape[1])

def keys(messages):
    return sorted((t.sample, t.kind, str(t.crc_ok), bytes(t.payload)) for t in messages)

# ---- isdbt/auto

@pytest.mark.kernels
@pytest.mark.parametrize("guard, layers, config", [
    (16, ((1, 0, 0, 0), (3, 2, 3, 1), (9, 1, 4, 0)), (True, 0, True)),   # a DQPSK partial-reception segment alone
    (8, ((4, 0, 1, 0), (9, 2, 0, 0)), (False, 4, False)),                # a few differential segments
    (8, ((7, 0, 1, 0), (6, 2, 0, 0)), (False, 7, False))])               # mostly differential: the other reading
def test_auto_finds_mode_guard_and_the_differential_segments(guard, layers, config):
    """Found at acquisition, then the very receiver isdbt/native is with the parameters given, from the first sample"""
    partial, nd, pd = config
    x, packets = signal(1, guard, layers, 5, partial, nd, pd)
    y = channel(x, 54321, -3.7, 28, 1)
    run = rp.profile.load("isdbt/auto").rx()
    run(rp.Data(y, Fs=FS, flush=True))
    got = run.take_messages()
    found = {"mode": "1", "guard": f"1/{guard}", "partial": partial, "differential": nd, "partial_differential": pd}
    assert run.found == found
    assert keys(got) == keys(receive(y, sizes=(len(y),), **found)) # (the stream is within one window)
    check_layer(got, "ts_a", packets[0], 20)

@pytest.mark.kernels
def test_auto_block_cuts():
    x, _ = signal(1, 32, TWO, 5)
    y = channel(x, 123456, -2.4, 28, 1)
    run = lambda sizes: keys(receive(y, sizes=sizes, profile="isdbt/auto"))
    whole = run((len(y),))
    assert any(k[1] == "ts_b" and k[2] == "True" for k in whole)
    assert run((100003, 0, 7, 400000)) == whole

@pytest.mark.slow
@pytest.mark.kernels
def test_auto_mode_3():
    x, packets = signal(3, 8, ((1, 1, 1, 2), (12, 3, 3, 1)), 5)
    got = receive(channel(x, 200000, 4.4, 28, 3, echo=0.2), profile="isdbt/auto")
    check_layer(got, "ts_a", packets[0], packets[0].shape[1])

@pytest.mark.slow
@pytest.mark.kernels
def test_mode_3():
    layers = ((1, 1, 1, 2), (12, 3, 3, 1)) # I = 2 and 1 in mode 3
    x, packets = signal(3, 8, layers, 7)
    y = channel(x, 200000, 4.4, 28, 3, echo=0.2)
    m = receive(y, mode="3", guard="1/8")
    for k, name in enumerate(("ts_a", "ts_b")):
        check_layer(m, name, packets[k], packets[k].shape[1])
