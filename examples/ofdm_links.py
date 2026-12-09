"""OFDM systems from resource maps: IEEE 802.11a/g, DVB-T, DAB and DAB+, transmitted and received

    python examples/ofdm_links.py

An OFDM signal in RPPS is a resource map (config/ofdm: which carrier of which symbol is data, a pilot, a preamble or empty,
and what the known ones hold) plus the operators every signal uses: `symbol.Carriers` puts data symbols on the map,
`wave.OFDMTx` / `OFDMRx` add and remove the cyclic prefix, `sync.CPSync`, `PilotAlign`, `OFDMFrameSync` and `Preamble`
find it, `sync.PilotEqualizer` takes the channel off and weighs each cell by |H|^2 for the demapper. Receiving is the
shipped profile; each transmitter here is the same operators the other way (DVB-T's is its profile's `tx()`; profiles
that end in branches, 802.11a/g and DAB, are receive only).
"""
import zlib

import numpy as np

import rpps as rp

# ---- IEEE 802.11a/g, 20 MS/s

def wifi_burst(psdu, mbps, seed=93):
    """One burst's samples: the PSDU (FCS included) at a rate, the scrambler from `seed` (1-127)"""
    table = rp.profile.table("ieee80211a/rate")
    row = next(r for r in table.rows.values() if r["mbps"] == mbps)
    m = rp.symbol.load_map("ieee80211a/20mhz")
    L = len(psdu)
    signal = [(row["rate"] >> i) & 1 for i in range(4)] + [0] + [(L >> i) & 1 for i in range(12)]
    signal += [sum(signal) & 1] + [0]*6
    def coded(bits, conv, ncbps, nbpsc):
        return (rp.Data(np.asarray(bits, bool), Fs=20e6, sps=1) * rp.code.load(f"conv/{conv}")
                * rp.code.load("interleave/block/ieee80211a_ofdm", ncbps=ncbps, nbpsc=nbpsc))
    head = coded(signal, "k7_133_171/1_2", 48, 1) * rp.symbol.load("psk/bpsk", "R180")
    ndbps = mbps*4 # data bits an OFDM symbol
    bits = np.zeros(-(-(16 + 8*L + 6)//ndbps)*ndbps, bool) # SERVICE, PSDU (octets least significant bit first), tail, pad
    bits[16:16 + 8*L] = np.unpackbits(np.frombuffer(psdu, np.uint8), bitorder="little")
    scrambled = np.array((rp.Data(bits) * rp.code.scram.load("additive/ieee80211a_ofdm", seed=seed)).bits())
    scrambled[16 + 8*L:16 + 8*L + 6] = False # the tail returns the encoder to zero
    body = coded(scrambled, row["conv"], row["ncbps"], row["nbpsc"]) * rp.symbol.load(row["constellation"], row["mapping"])
    symbols = np.concatenate((head.data, body.data))
    grid = rp.Data(symbols, Fs=20e6*48/80, sps=1, flush=True) * rp.symbol.Carriers(m) # (the preamble comes with the map)
    return np.asarray((grid + rp.wave.OFDMTx(**m.timing())).data)

def wifi_frame(rng, octets):
    """A PSDU: random octets and their CRC-32"""
    body = rng.integers(0, 256, octets - 4, np.uint8).tobytes()
    return body + zlib.crc32(body).to_bytes(4, "little")

# ---- DVB-T, 64/7 MS/s (8 MHz)

def dvbt(packets, **params):
    """MPEG-TS packets as DVB-T samples: the profile's transmit side"""
    tx = rp.profile.load("dvbt/native", **params).tx()
    return np.asarray(tx(rp.Data(b"".join(packets), Fs=64e6/7, sps=1, flush=True)).data)

def ts_packets(rng, n):
    return [bytes([0x47, 0x01, 0x00, 0x10 | (k & 15)]) + rng.bytes(184) for k in range(n)]

# ---- DAB and DAB+, 2.048 MS/s

# Per transmission mode: carriers, CIFs a transmission frame, FIBs a CIF, the frame's samples
DAB_MODES = {1: (1536, 4, 3, 196608), 2: (384, 1, 3, 49152), 3: (192, 1, 4, 49152), 4: (768, 2, 3, 98304)}
# A few rows of EN 300 401 table 8, the short form: "kbit/s_protection level": (table index, capacity units)
DAB_UEP = {"32_5": (0, 16), "32_1": (4, 35), "64_1": (18, 70), "128_3": (35, 96)}

def bits_of(data):
    return np.unpackbits(np.frombuffer(data, np.uint8)).astype(bool)

def fig(kind, data):
    """A Fast Information Group: its type (3 bits), its length in bytes (5), its data (EN 300 401 5.2.2)"""
    return bytes([kind << 5 | len(data)]) + data

def fib(figs):
    """A FIB's 30 bytes: the FIGs, the end marker where there is room, zeros"""
    return (figs + (b"\xff" if len(figs) < 30 else b"")).ljust(30, b"\0")

def subchannel_entry(subch, start, protection):
    """One sub-channel of FIG 0/1 (6.2.1): protection is (table index,) short form, or (option, level, capacity units)"""
    if len(protection) == 1:
        return (subch << 10 | start).to_bytes(2, "big") + bytes([protection[0]])
    option, level, size = protection
    return (subch << 10 | start).to_bytes(2, "big") + (1 << 15 | option << 12 | level << 10 | size).to_bytes(2, "big")

def service_entry(sid, components):
    """One programme service of FIG 0/2 (6.3.1): components [(sub-channel, primary, audio service component type)]"""
    return sid.to_bytes(2, "big") + bytes([len(components)]) + b"".join(
        (ty << 8 | sub << 2 | primary << 1).to_bytes(2, "big") for sub, primary, ty in components)

def dab_fibs(rng, count, per_cif, subch, start, protection, sid):
    """The FIBs of `count` CIFs: FIG 0/1 (another sub-channel before the one meant, and the next configuration's, to be
    left alone), FIG 0/2 (another service before it, whose primary component is not its first), a label, filling"""
    other = subch ^ 1
    organisation = fig(0, bytes([0x01]) + subchannel_entry(other, 800, (0, 2, 12))
                       + subchannel_entry(subch, start, protection))
    coming = fig(0, bytes([0x81]) + subchannel_entry(subch, 500, (0, 3, 8)))
    services = fig(0, bytes([0x02]) + service_entry(sid ^ 0x101, [(other, 1, 0)])
                   + service_entry(sid, [(other, 0, 0), (subch, 1, 63)]))
    out = []
    for c in range(count):
        label = fig(1, bytes([0x00]) + sid.to_bytes(2, "big") + rng.bytes(8))
        group = [fib(organisation), fib(services), fib(coming + label)] + [fib(label) for _ in range(per_cif - 3)]
        out += group
    return out

def dab(rng, frames, mode=1, subch=5, sid=0xC221, start=0, size=48, n=8, level="3-A", audio="", logical=None):
    """`frames` transmission frames of a mode with one sub-channel (`subch`: `size` capacity units from `start`, n x 8
    kbit/s, an equal protection `level`, or `audio` an unequal one, "128_3") carrying `logical` frames (default random),
    the rest of the CIFs random, and the FIC saying so. Gives (samples, FIBs, the sub-channel's logical frames)"""
    K, cifs_a_frame, fibs_a_cif, TF = DAB_MODES[mode]
    m = rp.symbol.load_map(f"dab/mode{mode}")
    def disperse(bits, period): # restarted every `period` bits, as the profile's step with a "length"
        scrambler = rp.code.scram.load("additive/drm_energy")
        scrambler.control(length=period)
        return (rp.Data(bits) * scrambler).bits()
    fib_check = rp.link.load("header/dab_fib").fcs
    count = cifs_a_frame*frames
    if audio:
        index, size = DAB_UEP[audio]
        protection, n = (index,), int(audio.split("_")[0])//8
    else:
        protection = ("AB".index(level[-1]), int(level[0]) - 1, size)
    fibs = dab_fibs(rng, count, fibs_a_cif, subch, start, protection, sid)
    logical = [rng.bytes(24*n) for _ in range(count)] if logical is None else logical[:count]
    fic_code = rp.code.load("block/uep/dab_fic", blocks=29 if mode == 3 else 21)
    words = []
    for c in range(count): # FIC: a CIF's FIBs, each with its CRC, dispersed and coded together
        group = fibs[fibs_a_cif*c:fibs_a_cif*(c + 1)]
        group = np.concatenate([np.concatenate((bits_of(f), fib_check.field(bits_of(f)))) for f in group])
        words.append((rp.Data(disperse(group, 256*fibs_a_cif)) * fic_code).bits())
    code = (rp.code.load(f"block/uep/dab_audio_{audio}") if audio
            else rp.code.load("block/uep/dab_eep", n=n, level=level))
    msc = [(rp.Data(disperse(bits_of(f), 192*n)) * code).bits() for f in logical]
    interleaved = (rp.Data(np.concatenate(msc)) * rp.code.load("interleave/forney/dab_time", n=64*size)).bits()
    cifs = rng.integers(0, 2, (count, 55296)).astype(bool)
    cifs[:, 64*start:64*(start + size)] = np.asarray(interleaved).reshape(count, 64*size)
    bits = np.concatenate([np.concatenate((np.concatenate(words[c:c + cifs_a_frame]),
                                           cifs[c:c + cifs_a_frame].reshape(-1))) for c in range(0, count, cifs_a_frame)])
    cells = len(bits)//2/frames # QPSK symbols a frame
    grid = (rp.Data(bits, Fs=2.048e6*cells/TF, sps=1, flush=True) * rp.code.load("interleave/block/dab_qpsk", n=2*K)
            * rp.symbol.load("psk/qpsk", "dvb-s2")
            * rp.symbol.Interleave("block/dab_frequency", m=K*4//3) * rp.symbol.Carriers(m))
    return np.asarray((grid + rp.wave.OFDMTx(**m.timing())).data), fibs, logical

def crc_bytes(data, poly, init, xorout):
    """A 16-bit CRC, most significant bit first, a bit at a time"""
    reg = init
    for byte in data:
        for i in range(7, -1, -1):
            reg = ((reg << 1) ^ (poly if (reg >> 15 ^ byte >> i) & 1 else 0)) & 0xFFFF
    return (reg ^ xorout).to_bytes(2, "big")

def rs_parity(message, parity=10):
    """Reed-Solomon check bytes over GF(256), x^8 + x^4 + x^3 + x^2 + 1, generator roots alpha^0 up (TS 102 563 6.1)"""
    exp, log = [0]*510, [0]*256
    x = 1
    for i in range(255):
        exp[i] = exp[i + 255] = x
        log[x] = i
        x = x << 1 ^ (0x11D if x & 0x80 else 0)
    times = lambda a, b: exp[log[a] + log[b]] if a and b else 0
    generator = [1]
    for i in range(parity): # (x + alpha^i), highest power first
        generator = [a ^ times(b, exp[i]) for a, b in zip(generator + [0], [0] + generator)]
    remainder = [0]*parity
    for byte in message:
        feedback = byte ^ remainder[0]
        remainder = [r ^ times(feedback, g) for r, g in zip(remainder[1:] + [0], generator[1:])]
    return bytes(remainder)

def superframes(rng, count, n, dac_rate=1, sbr=1):
    """`count` DAB+ audio super frames of a sub-channel of n x 8 kbit/s, random access units (TS 102 563 5.2, 6): (the
    logical frames that carry them, the access units)"""
    units = {(0, 1): 2, (1, 1): 3, (0, 0): 4, (1, 0): 6}[dac_rate, sbr]
    head = {2: 5, 3: 6, 4: 8, 6: 11}[units]
    logical, sent = [], []
    for _ in range(count):
        room = 110*n - head
        cuts = np.sort(rng.choice(np.arange(1, room//8), units - 1, replace=False))*8
        starts = [head] + [head + int(c) for c in cuts] + [110*n]
        body, aus = b"", []
        for a, b in zip(starts, starts[1:]):
            au = rng.bytes(b - a - 2)
            aus.append(au)
            body += au + crc_bytes(au, 0x1021, 0xFFFF, 0xFFFF)
        header = f"0{dac_rate}{sbr}1" + "0"*4 + "".join(f"{s:012b}" for s in starts[1:-1])
        header += "0"*(-len(header) % 8)
        header = int(header, 2).to_bytes(len(header)//8, "big")
        after = header + body
        frame = crc_bytes(after[:9], 0x782F, 0, 0) + after # the Fire code over bytes 2 to 10
        words = [frame[i::n] for i in range(n)] # virtual interleaving: codeword i takes every n-th byte
        words = [w + rs_parity(w) for w in words]
        out = bytes(words[k % n][k//n] for k in range(120*n))
        logical += [out[k*24*n:(k + 1)*24*n] for k in range(5)]
        sent += aus
    return logical, sent

# ---- a channel and the receivers

def channel(x, rng, snr_db, cfo, echoes=((0, 1), (5, 0.5j), (9, -0.25)), lead=3000, tail=3000):
    """Silence, the signal through echoes [(delay in samples, gain)], a carrier offset (cycles a sample) and noise
    `snr_db` under the signal's power"""
    power = np.mean(np.abs(x[np.abs(x) > 0])**2)
    h = np.zeros(max(d for d, _ in echoes) + 1, complex)
    for d, g in echoes:
        h[d] = g
    y = np.convolve(np.concatenate((np.zeros(lead), x, np.zeros(tail))), h/np.linalg.norm(h))
    y = y*np.exp(2j*np.pi*cfo*np.arange(len(y)) + 1j)
    sd = np.sqrt(power/10**(snr_db/10)/2)
    return (y + sd*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)

def receive(profile, x, Fs, cuts=None, **params):
    """The messages a profile decodes from samples, given in blocks of `cuts` samples (None: all at once)"""
    run = rp.profile.load(profile, **params).rx()
    stream, at, messages = None, 0, []
    for n in cuts if cuts is not None else [len(x)]:
        if at >= len(x):
            break
        block = rp.Data(x[at:at + n], Fs=Fs, flush=at + n >= len(x), stream=stream)
        stream, at = block.stream, at + n
        run(block)
        messages += run.take_messages()
    return messages

def main():
    rng = np.random.default_rng(1)

    # 802.11a/g: three bursts at three rates, 150 kHz off, through echoes
    sent = [(wifi_frame(rng, 200), mbps) for mbps in (6, 24, 54)]
    gap = np.zeros(800, np.complex64)
    air = np.concatenate([np.concatenate((wifi_burst(f, r), gap)) for f, r in sent])
    got = receive("ieee80211a/ofdm", channel(air, rng, 32, 150e3/20e6), 20e6)
    frames = [bytes(m.payload) for m in got if m.kind == "psdu" and m.crc_ok]
    assert frames == [f[:-4] for f, _ in sent]
    print(f"802.11a/g: {len(frames)} of {len(sent)} PSDUs, rates", [m.fields["rate"] for m in got if m.kind == "signal"])

    # DVB-T 2K, 16-QAM 2/3: a few subcarriers off. The transmitter sends null packets after the data until its outer
    # interleaver has given it all out, so every packet comes back
    packets = ts_packets(rng, 80)
    got = receive("dvbt/native", channel(dvbt(packets, constellation="16qam", rate="2/3"), rng, 20, 3.4/2048), 64e6/7,
                  constellation="16qam", rate="2/3")
    good = [bytes(m.payload) for m in got if m.crc_ok and m.payload[1:3] != b"\x1f\xff"] # (not the null packets)
    assert good == packets
    print(f"DVB-T: {len(good)} of {len(packets)} TS packets")

    # DAB+: the carrier 5.3 kHz off; the sub-channel of a service, found by the FIC. The first 15 logical frames fill the
    # time deinterleaver, then every audio super frame (5 logical frames) gives its access units
    audio, units = superframes(rng, 8, 8)
    x, fibs, logical = dab(rng, 10, logical=audio)
    got = receive("dab/mode1", channel(x, rng, 15, 5.3e3/2.048e6, ((0, 1), (60, 0.5j)), lead=40000), 2.048e6,
                  service=0xC221)
    fic = [bytes(m.payload) for m in got if m.kind == "fib" and m.crc_ok]
    msc = [bytes(m.payload) for m in got if m.kind == "msc"]
    aus = [bytes(m.payload) for m in got if m.kind == "au" and m.crc_ok]
    where = next(m.fields for m in got if m.kind == "subchannel")
    assert fic == fibs and msc[15:] == logical[:len(msc) - 15] and len(msc) == len(logical)
    assert aus == units[:len(aus)] and len(aus) >= 3*4
    print(f"DAB+: {len(fic)} of {len(fibs)} FIBs, sub-channel {where['subchid']} at {where['start']}, "
          f"{len(msc) - 15} logical frames after the interleaver's 15, {len(aus)} access units")

if __name__ == "__main__":
    main()
