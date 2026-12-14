"""GBAS VHF data broadcast bursts (gbas/vdb), against the examples of ICAO Annex 10 Vol I Attachment D 7.15 (Tables D-7, D-7A, D-9 and
D-10A: each gives the bits entering the scrambler as hex and the D8PSK symbols sent, in units of pi/4) and against a transmitter written
here from Appendix B 3.6: the CRC-32Q, the (25,20) code, Reed-Solomon (255,249) with its virtual fill, the scrambler and Table B-58.

The standard's examples are exact (bits and symbols); the RF filter (a raised cosine split into a root raised cosine each side)
is assumed, so signals are made with it."""
import numpy as np
import pytest

import rpps as rp
from support.radio_tx import rrc

SPS = 4
FS = 10500*SPS
# (bits entering the scrambler as hex digits without spaces: the first digit one bit, the rest four bits each, the first bit sent first;
# D8PSK symbols
# from the first ramp-up symbol to the last ramp-down symbol, units of pi/4)
EXAMPLES = {
    "D-7 (Type 1)": (
        ("04610105530CA1080BC17C220280000FF40FF26001CFF8C40C0DF01207E39FF13008820606F01307BF6001CFFCC40A0DF01E"
            "80AF0FF023F1020606F0153D0CF43AE94B70797C6"),
        ("0000003511204546316501001270771671645524740357722623462145311123224600755223247716617052047504220772"
            "4363407335350512074645741125225452527317151351047466131717451062264217157064673450463654102507135576"
            "55745512222")),
    "D-7A (Type 101)": (
        ("041601B5573A4A8A67417C220E80000FF0040FF2680AFFF8C207E39FF400088307BD980C7FFCCE80AF0FF05FF10201EF9114"
            "66B736F6733"),
        ("0000003511204546316501050634546357026113513746611512337612066670447763070422500002735027733731521323"
            "01000470627274137202477245241271570415442724011016774457130366447212222")),
    "D-9 (Type 4, two FAS blocks)": (
        ("042900D5573A4A8803817C380000000FF5E408B001CFF4640C0DF010CD3254C5573A4A84014A41700009F8028008859C80D5"
            "117EBE53A80A0981E2600006040958658F724B84E07022CD5F03A47"),
        ("0000003511204546316501075633657460137224741457722646713256422234304437000556572206506741736473322724"
            "2654633452273157533333421734427512356034205766270254174312140342103670316613465674336207712137275607"
            "553151671713503134423411274444")),
    "D-10A (Type 11)": (
        ("047601A5530CA10D08C17C0A02830160032FF0C4C2029FF2D003078401E00348004A4E81F7F407F20E05E0A0060FF746C309"
            "BA0F47DA2823BE7C9"),
        ("0000003511204546316501014270113013067746604571144023462131760262763577050772555113760416176157004334"
            "1354250471165373664634577501640152233474212171757170161620536554436641033007777")),
}

STEP = {(0, 0, 0): 0, (0, 0, 1): 1, (0, 1, 1): 2, (0, 1, 0): 3, (1, 1, 0): 4, (1, 1, 1): 5, (1, 0, 1): 6, (1, 0, 0): 7}
SYNC = [int(c) for c in "010001111101111110001100011101100000011110010000"][::-1] # (the rightmost bit first)
H = [[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
     [1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1], [1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1],
     [0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1]]

def hexbits(s):
    return [int(s[0])] + [int(b) for c in s[1:] for b in format(int(c, 16), "04b")]

def crc32q(bits):
    r = 0
    for b in bits:
        top = (r >> 31) & 1
        r = (r << 1) & 0xFFFFFFFF
        if top ^ int(b):
            r ^= 0x814141AB
    return [int(c) for c in format(r, "032b")]

def field(value, n):
    return [(value >> i) & 1 for i in range(n)] # (least significant bit first)

def rs_checks(block):
    """The six check symbols of a block of bytes (the first bit sent least significant), 249 - len zeros after it"""
    exp, x = [0]*510, 1
    for i in range(255):
        exp[i] = exp[i + 255] = x
        x <<= 1
        if x & 0x100:
            x ^= 0x187
    log = {exp[i]: i for i in range(255)}
    mul = lambda a, b: 0 if a == 0 or b == 0 else exp[log[a] + log[b]]
    gen = [1]
    for i in range(120, 126):
        nxt = [0]*(len(gen) + 1)
        for j, c in enumerate(gen):
            nxt[j] ^= c
            nxt[j + 1] ^= mul(c, exp[i])
        gen = nxt
    rem = list(block) + [0]*(249 - len(block)) + [0]*6
    for j in range(249):
        c = rem[j]
        if c:
            for k in range(1, 7):
                rem[j + k] ^= mul(gen[k], c)
    return rem[249:][::-1] # (b0 first)

def scramble(bits):
    reg, out = [int(c) for c in "110100101011001"], []
    for _ in range(len(bits) + 15):
        out.append(reg[-1])
        reg = [reg[-1] ^ reg[0]] + reg[:-1]
    return [b ^ s for b, s in zip(bits, out[15:])]

def unscrambled(ssid, block):
    """The bits entering the scrambler: SSID, transmission length, training FEC, the block, its application FEC"""
    d = field(ssid, 3) + field(len(block) + 48, 17)
    train = d + [sum(a*b for a, b in zip(H[j], d)) % 2 for j in range(5)]
    octs = [sum(block[8*i + j] << j for j in range(8)) for i in range(len(block)//8)]
    fec = [int(b) for v in rs_checks(octs) for b in format(v, "08b")]
    return train + list(block) + fec

def message_block(gbas_id, mtype, message, rng=None):
    """Header, message (bits) and CRC as sent"""
    body = field(0xAA, 8) + field(gbas_id, 24) + field(mtype, 8) + field((len(message) + 80)//8, 8) + list(message)
    return body + crc32q(body)

def phases(bits):
    allb = [0]*15 + SYNC + scramble(bits) + [0]*(-len(bits) % 3) + [0]*9
    ph, out = 0, []
    for i in range(0, len(allb), 3):
        ph = (ph + STEP[tuple(allb[i:i + 3])]) % 8
        out.append(ph)
    return out

def waveform(ph, esn0=None, rng=None, lead=8000, cfo=0.0, rot=1.1):
    s = np.exp(1j*np.pi/4*np.asarray(ph))
    up = np.zeros(len(s)*SPS, complex)
    up[::SPS] = s
    x = np.convolve(up, rrc(0.6, SPS, 16)/SPS, "full")
    x = x/np.sqrt(np.mean(np.abs(x)**2))
    x = np.concatenate((np.zeros(lead, complex), x, np.zeros(3000, complex)))
    x = x*np.exp(1j*(2*np.pi*cfo/FS*np.arange(len(x)) + rot))
    rng = rng or np.random.default_rng(0)
    sigma = 1e-3 if esn0 is None else np.sqrt(SPS/10**(esn0/10)/2)
    return (x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, nbytes):
    rx = rp.profile.load("gbas/vdb", bytes=nbytes).rx()
    rx(rp.Data(x, Fs=FS, sps=SPS, flush=True))
    return rx.take_messages()

def packets(msgs):
    return [m for m in msgs if m.crc_ok]

@pytest.mark.parametrize("name", EXAMPLES)
def test_the_transmitter_here_makes_the_example(name):
    bits, syms = hexbits(EXAMPLES[name][0]), [int(c) for c in EXAMPLES[name][1]]
    block = bits[25:-48]
    assert len(block) % 8 == 0
    assert unscrambled(sum(b << i for i, b in enumerate(bits[:3])), block) == bits # (the training FEC, the CRC's place, the check symbols)
    whole = 21 + len(bits)//3 # (the symbols before the fill bits, which D-9 scrambles and D-7 does not: optional, 3.6.3.3.6.1)
    assert phases(bits)[:whole] == syms[:whole]
    assert crc32q(block[:-32]) == block[-32:]

@pytest.mark.parametrize("name", EXAMPLES)
def test_the_example_is_received(name):
    bits, syms = hexbits(EXAMPLES[name][0]), [int(c) for c in EXAMPLES[name][1]]
    block = bits[25:-48]
    got = receive(waveform(syms), len(block)//8)
    train, pkt = [m for m in got if m.kind == "train"], packets(got)
    assert len(train) == 1 and len(pkt) == 1
    assert train[0].fields["ssid"] == sum(b << i for i, b in enumerate(bits[:3]))
    assert train[0].fields["length"] == len(block) + 48
    assert [int(b) for b in np.unpackbits(np.frombuffer(bytes(pkt[0].payload), np.uint8))[:len(block) - 80]] == block[48:-32]
    assert pkt[0].fields["block_id"] == 0xAA and pkt[0].fields["length"] <= len(block)//8 # (D-9 holds two blocks: the first is read)

def test_the_first_example_is_transmitted():
    name = "D-7 (Type 1)"
    bits, syms = hexbits(EXAMPLES[name][0]), [int(c) for c in EXAMPLES[name][1]]
    block = bits[25:-48]
    tx = rp.profile.load("gbas/vdb").tx()
    data = rp.Data(np.array(block[48:-32], bool), Fs=10500.0, sps=1, flush=True)
    fields = {"train": {"ssid": 4}, "packet": {"block_id": 0xAA, "gbas_id": sum(b << i for i, b in enumerate(block[8:32])), "type": 1}}
    tx(data, fields=fields)
    y = np.asarray(tx(data, fields=fields).data)
    y = y[:np.flatnonzero(np.abs(y) > 1e-6)[-1] + 1]
    ref = waveform(syms[5:-3], lead=0, rot=0.0)[:len(y)]
    c = np.abs(np.correlate(y, ref, "full"))
    assert c.max()/np.sqrt(np.sum(np.abs(y)**2)*np.sum(np.abs(ref)**2)) > 0.97

@pytest.mark.parametrize("nbytes", [12, 40, 91, 222])
def test_blocks_of_any_length_with_a_carrier_offset_and_noise(nbytes):
    rng = np.random.default_rng(nbytes)
    message = [int(b) for b in rng.integers(0, 2, 8*(nbytes - 10))]
    block = message_block(0x08530C, 1 + nbytes % 7, message)
    syms = phases(unscrambled(int(rng.integers(0, 8)), block))
    got = packets(receive(waveform(syms, esn0=22.0, rng=rng, cfo=-25.0), nbytes))
    assert len(got) == 1 and got[0].fields["gbas_id"] == 0x08530C

def test_noise_alone_gives_no_packet():
    rng = np.random.default_rng(6)
    z = (0.3*(rng.standard_normal(200000) + 1j*rng.standard_normal(200000))).astype(np.complex64)
    assert packets(receive(z, 61)) == []
