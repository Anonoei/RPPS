"""DAB packet mode FEC frame (EN 300 401 5.3.5): the Application Data Table of 12 rows by 188 columns filled column by column,
each row a shortened RS (204, 188) codeword (g = (x + 1)(x + 2)...(x + 2^15), field x^8 + x^4 + x^3 + x^2 + 1) written out here,
the RS Data Table of 12 by 16 sent column by column after the packets"""
import numpy as np

import rpps as rp


def gf_tables():
    exp, log, x = [0]*512, [0]*256, 1
    for i in range(255):
        exp[i], log[x] = x, i
        x <<= 1
        if x & 256:
            x ^= 0x11D
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    return exp, log

EXP, LOG = gf_tables()

def mul(a, b):
    return 0 if not a or not b else EXP[LOG[a] + LOG[b]]

def generator():
    g = [1]
    for i in range(16):
        r = EXP[i]
        g = [(g[j - 1] if j else 0) ^ (mul(g[j], r) if j < len(g) else 0) for j in range(len(g) + 1)] # times (x + r), lowest power first
    return g[::-1] # highest power first

G = generator()

def parity(row):
    """The 16 parity bytes of a 188-byte message: the remainder of m(x) x^16 over g(x)"""
    reg = [0]*16
    for m in row:
        fb = m ^ reg[0]
        reg = reg[1:] + [0]
        for j in range(16):
            reg[j] ^= mul(fb, G[j + 1])
    return reg

def frame(data):
    table = np.array(data, np.uint8).reshape(188, 12).T # column by column
    rs = np.array([parity(r) for r in table.tolist()], np.uint8) # 12 rows x 16 columns
    return np.concatenate((table.T.reshape(-1), rs.T.reshape(-1)))

def test_the_fec_frame_is_the_table_row_codewords_column_by_column():
    data = np.random.default_rng(3).integers(0, 256, 2256, dtype=np.uint8)
    c = rp.code.load("block/chain/dab_fec")
    out = np.packbits(np.asarray(c.encoder.encode(np.unpackbits(data)))).astype(np.uint8)
    want = frame(data)
    assert len(out) == 2256 + 192 and np.array_equal(out[:2256], data)
    assert np.array_equal(out, want)

def test_it_corrects_eight_bytes_a_row():
    rng = np.random.default_rng(4)
    data = rng.integers(0, 256, 2256, dtype=np.uint8)
    c = rp.code.load("block/chain/dab_fec")
    word = np.unpackbits(frame(data)).astype(bool)
    bytes_ = word.reshape(-1, 8)
    for r in range(12):
        for col in rng.choice(204, 8, replace=False):
            bytes_[(col*12 + r) if col < 188 else 2256 + (col - 188)*12 + r] ^= True
    got = np.asarray(c.decoder.decode(bytes_.reshape(-1))).astype(bool)
    assert np.array_equal(np.packbits(got), data)

def test_the_rs_data_table_goes_into_nine_fec_packets():
    from support.signals import as_data_bits, hard
    data = np.random.default_rng(5).integers(0, 256, 2256, dtype=np.uint8)
    rs = frame(data)[2256:]
    field = np.concatenate((rs, np.zeros(6, np.uint8))).reshape(9, 22)
    for n in range(9):
        head = np.unpackbits(np.array([(n << 10 | 1022) >> 8, (n << 10 | 1022) & 255], np.uint8))
        out = as_data_bits(np.concatenate((head, np.unpackbits(field[n]))).astype(bool)) / rp.link.load("header/dab_fec_packet")
        last = out.stream.est["dab_fec_packet"]["last"]
        assert (last["counter"], last["address"], last["packet_length"]) == (n, 1022, 0)
        assert np.array_equal(np.packbits(hard(out)), field[n])
