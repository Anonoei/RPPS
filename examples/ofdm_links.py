"""OFDM systems from resource maps: IEEE 802.11a/g, DVB-T and DAB, transmitted and received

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
                * rp.code.load("interleave/block/wifi_ofdm", ncbps=ncbps, nbpsc=nbpsc))
    head = coded(signal, "k7_133_171/1_2", 48, 1) * rp.symbol.load("psk/bpsk", "R180")
    ndbps = mbps*4 # data bits an OFDM symbol
    bits = np.zeros(-(-(16 + 8*L + 6)//ndbps)*ndbps, bool) # SERVICE, PSDU (octets least significant bit first), tail, pad
    bits[16:16 + 8*L] = np.unpackbits(np.frombuffer(psdu, np.uint8), bitorder="little")
    scrambled = np.array((rp.Data(bits) * rp.code.scram.load("additive/wifi_ofdm", seed=seed)).bits())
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

# ---- DAB, 2.048 MS/s

# Per transmission mode: carriers, CIFs a transmission frame, FIBs a CIF, the frame's samples
DAB_MODES = {1: (1536, 4, 3, 196608), 2: (384, 1, 3, 49152), 3: (192, 1, 4, 49152), 4: (768, 2, 3, 98304)}

def dab(rng, frames, start=0, size=48, n=8, level="3-A", mode=1, audio=""):
    """`frames` transmission frames of a mode with random FIBs and one sub-channel (`size` capacity units from `start`,
    n x 8 kbit/s, an equal protection level, or `audio` an unequal one), the rest of the CIFs random. Gives (samples,
    FIBs, the sub-channel's logical frames)"""
    K, cifs_a_frame, fibs_a_cif, TF = DAB_MODES[mode]
    m = rp.symbol.load_map(f"dab/mode{mode}")
    def disperse(bits, period): # restarted every `period` bits, as the profile's step with a "length"
        scrambler = rp.code.scram.load("additive/dab_energy")
        scrambler.control(length=period)
        return (rp.Data(bits) * scrambler).bits()
    fib_check = rp.link.load("header/dab_fib").fcs
    count = cifs_a_frame*frames
    fibs = [rng.bytes(30) for _ in range(fibs_a_cif*count)]
    logical = [rng.bytes(24*n) for _ in range(count)]
    bits_of = lambda b: np.unpackbits(np.frombuffer(b, np.uint8)).astype(bool)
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

    # DVB-T 2K, 16-QAM 2/3: a few subcarriers off. The last 11 packets stay in the outer interleaver
    packets = ts_packets(rng, 80)
    got = receive("dvbt/native", channel(dvbt(packets, constellation="16qam", rate="2/3"), rng, 20, 3.4/2048), 64e6/7,
                  constellation="16qam", rate="2/3")
    good = [bytes(m.payload) for m in got if m.crc_ok]
    assert good == packets[:len(good)] and len(good) >= len(packets) - 11
    print(f"DVB-T: {len(good)} of {len(packets)} TS packets")

    # DAB: the carrier 5.3 kHz off; the first 15 logical frames fill the time deinterleaver
    x, fibs, logical = dab(rng, 6)
    got = receive("dab/mode1", channel(x, rng, 15, 5.3e3/2.048e6, ((0, 1), (60, 0.5j)), lead=40000), 2.048e6)
    fic = [bytes(m.payload) for m in got if m.kind == "fib" and m.crc_ok]
    msc = [bytes(m.payload) for m in got if m.kind == "msc"]
    assert fic == fibs and msc[15:] == logical[:len(msc) - 15] and len(msc) == len(logical)
    print(f"DAB: {len(fic)} of {len(fibs)} FIBs, {len(msc) - 15} logical frames of the sub-channel after the interleaver's 15")

if __name__ == "__main__":
    main()
