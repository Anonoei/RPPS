"""The 8b/10b code (Widmer and Franaszek; IEEE 802.3 clause 36, Fiber Channel FC-FS): the standard's two tables and the
running-disparity rules, as an encoder to compare `config/fec/block/trellis/8b10b.json` with"""

# 5b/6b data code abcdei, EDCBA = 0..31: (RD-, RD+); a balanced word with one entry is the same in both
SIX = ["100111 011000", "011101 100010", "101101 010010", "110001", "110101 001010", "101001", "011001", "111000 000111",
       "111001 000110", "100101", "010101", "110100", "001101", "101100", "011100", "010111 101000",
       "011011 100100", "100011", "010011", "110010", "001011", "101010", "011010", "111010 000101",
       "110011 001100", "100110", "010110", "110110 001001", "001110", "101110 010001", "011110 100001", "101011 010100"]
# 3b/4b data code fghj, HGF = 0..7 (RD-, RD+); the last is D.x.P7, with D.x.A7 below
FOUR = ["1011 0100", "1001", "0101", "1100 0011", "1101 0010", "1010", "0110", "1110 0001"]
A7 = "0111 1000"

def _pair(s):
    w = s.split()
    return w[0], w[-1]

def encode(byte, rd):
    """(the 10 bits abcdeifghj as a string, the running disparity after) of data byte HGFEDCBA at running disparity rd (-1 or +1)"""
    x, y = byte & 31, byte >> 5
    six = _pair(SIX[x])[0 if rd < 0 else 1]
    rd6 = rd if six.count("1") == 3 else -rd
    four = _pair(FOUR[y])
    if y == 7 and (rd6 < 0 and x in (17, 18, 20) or rd6 > 0 and x in (11, 13, 14)):
        four = _pair(A7)
    four = four[0 if rd6 < 0 else 1]
    return six + four, rd6 if four.count("1") == 2 else -rd6

def tables():
    """next[state][byte] and output[state][byte] for the finite state machine: state 0 is RD-, 1 is RD+"""
    nxt, out = [[], []], [[], []]
    for s, rd in enumerate((-1, 1)):
        for b in range(256):
            w, rd2 = encode(b, rd)
            nxt[s].append(0 if rd2 < 0 else 1)
            out[s].append(int(w, 2))
    return nxt, out
