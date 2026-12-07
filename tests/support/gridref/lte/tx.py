"""An LTE downlink to test the receive side with: cell signals, MIB, CFI, a DCI 1A to the SI-RNTI and its PDSCH

    x = rp.grid.lte.tx.downlink(pci=77, ports=2, n_rb=15, frames=8, sib=bits)    # 3.84 MS/s, from subframe 0 of SFN 0

Every downlink subframe carries the reference signals of its ports and a PCFICH; the synchronization signals where
the duplex mode puts them; subframe 0 the PBCH (the MIB of its frame's SFN); subframe 5 of every even frame a DCI (1A,
localized or distributed, or 1C) in the common search space and the transport block `sib` on the PDSCH it allocates
(36.331 5.2.1.2: where SIB1 goes). TDD: the uplink subframes of the uplink-downlink configuration are silent and the
special ones carry only their control region and synchronization signals. Transmit diversity over the ports (6.3.4.3),
each port's resource grid to samples by its own IFFT; `channel` puts each port through a gain of its own, sums them and
adds a carrier offset, a delay and noise (cells on one carrier: the sum of their channels' outputs). Normal cyclic
prefix (3GPP TS 36.211, 36.212, 36.213).
"""
import numpy as np

from . import phy
from .cell import pss, sss
from .channels import _conv, _conv_rm, _turbo, _turbo_rm, crc_bits

# Uplink-downlink configurations (36.211 Table 4.2-2) and the PHICH's m_i in them (Table 6.9-1)
TDD_CONFIGS = ("DSUUUDSUUU", "DSUUDDSUUD", "DSUDDDSUDD", "DSUUUDDDDD", "DSUUDDDDDD", "DSUDDDDDDD", "DSUUUDSUUD")
TDD_MI = ((2, 1, 0, 0, 0, 2, 1, 0, 0, 0), (0, 1, 0, 0, 1, 0, 1, 0, 0, 1), (0, 0, 0, 1, 0, 0, 0, 0, 1, 0),
          (1, 0, 0, 0, 0, 0, 0, 0, 1, 1), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1), (0, 0, 0, 0, 0, 0, 0, 0, 1, 0),
          (1, 1, 0, 0, 0, 1, 1, 0, 0, 1))

def qpsk(bits):
    b = np.asarray(bits, float)
    return ((1 - 2*b[0::2]) + 1j*(1 - 2*b[1::2]))/np.sqrt(2)

def diversity(x, ports):
    """(ports, len(x)): what each port sends on the resource elements of a channel, in order (6.3.4.3)"""
    x = np.asarray(x, complex)
    y = np.zeros((ports, len(x)), complex)
    if ports == 1:
        y[0] = x
        return y
    s = 1/np.sqrt(2)
    if ports == 2:
        a, b = x[0::2], x[1::2]
        y[0, 0::2], y[0, 1::2] = s*a, s*b
        y[1, 0::2], y[1, 1::2] = -s*np.conj(b), s*np.conj(a)
        return y
    for q, (p1, p2) in ((0, (0, 2)), (2, (1, 3))):
        a, b = x[q::4], x[q + 1::4]
        y[p1, q::4], y[p1, q + 1::4] = s*a, s*b
        y[p2, q::4], y[p2, q + 1::4] = -s*np.conj(b), s*np.conj(a)
    return y

def qam(bits, qm):
    """QPSK, 16QAM and 64QAM as 36.211 7.1.2-7.1.4 write them: b0 the sign of I, b1 the sign of Q, b2.. the sizes"""
    b = 1 - 2*np.asarray(bits, float).reshape(-1, qm)
    if qm == 2:
        return (b[:, 0] + 1j*b[:, 1])/np.sqrt(2)
    if qm == 4:
        return (b[:, 0]*(2 - b[:, 2]) + 1j*b[:, 1]*(2 - b[:, 3]))/np.sqrt(10)
    return (b[:, 0]*(4 - b[:, 2]*(2 - b[:, 4])) + 1j*b[:, 1]*(4 - b[:, 3]*(2 - b[:, 5])))/np.sqrt(42)

TURBO_K = (*range(40, 513, 8), *range(528, 1025, 16), *range(1056, 2049, 32), *range(2112, 6145, 64)) # (Table 5.1.3-3's sizes)

def transport(tb, G, qm=2, rv=0):
    """The G bits of a transport block on the PDSCH (36.212 5.1): CRC-24A, segmented in blocks of the K sizes with CRC-24B where
    there are several, each turbo coded and rate matched to its share of G, then joined (one layer; LTE's sizes need no filler)"""
    c = np.concatenate((tb, crc_bits(tb, "crc24_lte_a"))).astype(np.uint8)
    B = len(c)
    C = 1 if B <= 6144 else -(-(B - 24)//(6144 - 24))
    Bp = B + (24*C if C > 1 else 0)
    Kp = min(k for k in TURBO_K if C*k >= Bp)
    Km = max((k for k in TURBO_K if k < Kp), default=0)
    Cm = 0 if C == 1 else (C*Kp - Bp)//(Kp - Km)
    sizes = [Km]*Cm + [Kp]*(C - Cm)
    assert sum(sizes) == Bp, "this transport block needs filler bits"
    g = G//qm
    out, at = [], 0
    for r, K in enumerate(sizes):
        blk = c[at:at + K - (24 if C > 1 else 0)]
        at += len(blk)
        if C > 1:
            blk = np.concatenate((blk, crc_bits(blk, "crc24_lte_b")))
        E = qm*(g//C) if r < C - g % C else qm*(-(-g//C))
        d = np.asarray(_turbo(K).encode(blk)).astype(np.uint8)
        out.append(np.asarray(_turbo_rm(K, E, rv).encode(d)).astype(np.uint8))
    return np.concatenate(out)

def riv(first, count, n_rb):
    """The resource indication value of a contiguous allocation (36.213 7.1.6.3)"""
    if count - 1 <= n_rb//2:
        return n_rb*(count - 1) + first
    return n_rb*(n_rb - count + 1) + (n_rb - 1 - first)

def _bits(v, n):
    return [(int(v) >> (n - 1 - i)) & 1 for i in range(n)]

def mib(n_rb, sfn, phich_ng=1.0, phich_duration=0):
    bw = {v: k for k, v in phy.BANDWIDTH.items()}[n_rb]
    return np.array(_bits(bw, 3) + _bits(phich_duration, 1) + _bits(phy.PHICH_NG.index(phich_ng), 2) + _bits(sfn >> 2, 8)
                    + [0]*10, np.uint8)

def tail_biting_encode(bits, E):
    c = _conv().encoder.encode(np.asarray(bits, np.uint8))
    return np.asarray(_conv_rm(len(bits), E).encode(c)).astype(np.uint8)

def dci_1a(n_rb, first, count, mcs, rv=0, tpc=0, distributed=0, gap=0, duplex="fdd"):
    """DCI 1A's payload bits

    For an allocation (first, count: virtual blocks), padded to its size (36.212 5.3.3.1.3)"""
    tdd = duplex == "tdd"
    b = ([1, distributed] + _bits(riv(first, count, n_rb), phy.riv_bits(n_rb)) + _bits(mcs, 5) + _bits(0, 4 if tdd else 3)
         + [gap] + _bits(rv, 2) + _bits(tpc, 2) + ([0, 0] if tdd else []))
    return np.array(b + [0]*(phy.dci_1a_size(n_rb, duplex) - len(b)), np.uint8)

def dci_1c(n_rb, first, count, mcs, gap=0):
    """DCI 1C's payload bits

    first and count (virtual blocks) multiples of N_RB^step, mcs the TBS's row"""
    step = phy.step_1c(n_rb)
    if first % step or count % step:
        raise ValueError(f"DCI 1C allocates in steps of {step}")
    n = phy.gaps(n_rb)[1]//step
    b = ([gap] if n_rb >= 50 else []) + _bits(riv(first//step, count//step, n), phy.dci_1c_size(n_rb) - 5 - (n_rb >= 50))
    return np.array(b + _bits(mcs, 5), np.uint8)

def subframe(pci, sf, sfn, n_rb, ports, cfi=1, phich_ng=1.0, dci=None, sib=None, rv=0, rnti=phy.SI_RNTI, cce=0, L=4,
             fmt="1A", duplex="fdd", uldl=1, extended=False, page=False, qm=2):
    """(ports, 14, 12 N_RB): what each port sends in a subframe

    qm: bits a symbol of the PDSCH (2, 4, 6)
    fmt: the DCI's format; uldl: TDD's uplink-downlink configuration; extended: the PHICH's duration;
    page: the DCI again on the paging RNTI, in CCEs 8..11"""
    nsc = 12*n_rb
    X = np.zeros((ports, 14, nsc), complex)
    kind = TDD_CONFIGS[uldl][sf] if duplex == "tdd" else "D"
    if kind == "U":
        return X
    for p in range(ports): # Reference signals (a special subframe's: those of its control region here)
        for slot in (0, 1):
            ns = 2*sf + slot
            for l in phy.CRS_SYMBOLS[p]:
                if kind == "D" or slot*7 + l < 3:
                    X[p, slot*7 + l, (phy.crs_shift(p, ns, l) + pci) % 6::6] = phy.crs_values(pci, ns, l, n_rb)
    k = 6*n_rb - 31 + np.arange(62) # Synchronization signals, on port 0
    if duplex == "fdd" and sf in (0, 5):
        X[0, 6, k] = pss((25, 29, 34)[pci % 3])
        X[0, 5, k] = sss(pci//3, pci % 3, sf // 5)
    if duplex == "tdd" and sf in (0, 5):
        X[0, 13, k] = sss(pci//3, pci % 3, sf // 5)
    if duplex == "tdd" and sf in (1, 6):
        X[0, 2, k] = pss((25, 29, 34)[pci % 3])
    def put(sym, k, l):
        X[:, l, k] += diversity(sym, ports)
    if sf == 0: # PBCH
        m = mib(n_rb, sfn, phich_ng, int(extended))
        crc = crc_bits(m, "crc16_xmodem") ^ np.array({1: [0]*16, 2: [1]*16, 4: [0, 1]*8}[ports], np.uint8)
        e = tail_biting_encode(np.concatenate((m, crc)), 1920) ^ phy.gold(pci, 1920)
        q = sfn % 4
        put(qpsk(e[q*480:(q + 1)*480]), *phy.pbch_res(pci, n_rb))
    short = phy.short_phich(duplex, sf)
    if extended: # (the control region holds the PHICH)
        cfi = max(cfi, (2 if short else 3) - (n_rb <= 10))
    w = phy.CFI_WORDS[cfi] ^ phy.gold(((sf + 1)*(2*pci + 1) << 9) + pci, 32) # PCFICH
    put(qpsk(w), *phy.pcfich_res(pci, n_rb, ports))
    if dci is not None: # PDCCH: the DCI in CCEs cce..cce+L-1, the rest of the region <NIL>
        mi = TDD_MI[uldl][sf] if duplex == "tdd" else 1
        regs = phy.control_regs(pci, n_rb, phy.control_symbols(cfi, n_rb), phy.phich_groups(phich_ng, n_rb, mi), ports,
                                extended, short)
        M = len(regs)
        c = np.concatenate((dci, crc_bits(dci, "crc16_xmodem") ^ np.array(_bits(rnti, 16), np.uint8)))
        bits = np.zeros(8*M, np.uint8)
        bits[72*cce:72*(cce + L)] = tail_biting_encode(c, 72*L)
        nil = np.ones(8*M, bool)
        nil[72*cce:72*(cce + L)] = False
        if page:
            c = np.concatenate((dci, crc_bits(dci, "crc16_xmodem") ^ np.array(_bits(0xFFFE, 16), np.uint8)))
            bits[72*8:72*12] = tail_biting_encode(c, 72*4)
            nil[72*8:72*12] = False
        bits ^= phy.gold((sf << 9) + pci, 8*M)
        quads = qpsk(bits).reshape(M, 4)
        quads[nil.reshape(M, 8)[:, 0]] = 0
        w = quads[np.asarray(phy.subblock_perm(M))] # The quadruplet interleaver, then the shift by the cell
        wbar = w[(np.arange(M) + pci) % M]
        put(wbar.reshape(-1), *phy._res(regs, pci, ports))
    if sib is not None: # PDSCH: the transport block the DCI allocated
        d = phy.parse_1c(dci, n_rb) if fmt == "1C" else phy.parse_1a(dci, n_rb, duplex)
        blocks, _ = phy.allocation({**d, "format": fmt}, n_rb)
        k, l = phy.pdsch_res(blocks, phy.control_symbols(cfi, n_rb), pci, sf, n_rb, ports, duplex)
        e = transport(np.asarray(sib, np.uint8), qm*len(k), qm, rv)
        e ^= phy.gold((rnti << 14) + (sf << 9) + pci, len(e))
        put(qam(e, qm), k, l)
    return X

def modulate(X, nfft):
    """(ports, samples): each port's grid (ports, 14 n, 12 N_RB) to samples, a subframe per 14 symbols"""
    ports, nsym, nsc = X.shape
    n_rb = nsc//12
    cp0, cp = phy.cp_lengths(nfft)
    b = phy.sc_bin(np.arange(nsc), nfft, n_rb)
    out = []
    for i in range(nsym):
        F = np.zeros((ports, nfft), complex)
        F[:, b] = X[:, i]
        t = np.fft.ifft(F, axis=1)*np.sqrt(nfft)
        c = cp0 if i % 7 == 0 else cp
        out.append(np.concatenate((t[:, -c:], t), axis=1))
    return np.concatenate(out, axis=1)

def downlink(pci=77, ports=2, n_rb=15, frames=4, sib=None, mcs=None, first=None, count=None, cfi=None, phich_ng=1.0,
             sfn0=0, L=4, fmt="1A", distributed=False, gap=0, rv=0, duplex="fdd", uldl=1, extended=False, page=False,
             rnti=phy.SI_RNTI):
    """(ports, samples) of a downlink at the rate of n_rb's FFT

    From subframe 0 of frame sfn0, `frames` radio frames (6 RB: 1.92 MS/s, 15: 3.84, 25: 7.68, 50: 15.36). sib: the
    transport block in subframe 5 of every even frame: its length a TBS of the 1A table at N_PRB^1A 2, or of the 1C table
    with fmt "1C" (the mcs is found for it), on `count` virtual blocks from `first` (distributed 1A and 1C: distributed
    ones, over gap `gap`), redundancy version rv (a 1C does not say it); its DCI at aggregation L. cfi: default the smallest
    whose control region holds L CCEs. duplex, uldl, extended: see `subframe`

    rnti: a C-RNTI (fmt "1A": the block's length is the table's TBS of the mcs's I_TBS over `count` blocks, 2, 4 or 6 bits a symbol
    by the mcs, 36.213 7.1.7) sends `sib` as that UE's data"""
    if cfi is None:
        mi = TDD_MI[uldl][5] if duplex == "tdd" else 1
        cfi = next(c for c in ((3,) if extended else (1, 2, 3))
                   if len(phy.control_regs(pci, n_rb, phy.control_symbols(c, n_rb), phy.phich_groups(phich_ng, n_rb, mi),
                                           ports, extended)) >= 9*L)
    nfft = {v: k for k, v in phy.N_RB.items()}[n_rb]
    user = rnti not in (phy.SI_RNTI, 0xFFFE)
    qm = (2 if mcs < 10 else 4 if mcs < 17 else 6) if user and mcs is not None else 2
    dci = None
    if sib is not None:
        step = phy.step_1c(n_rb) if fmt == "1C" else 1
        if count is None: # (the allocation holds the block)
            count = (2 if n_rb <= 6 else 4) if step == 1 else 2*step if n_rb > 6 else 2
        first = 0 if first is None else first
        if fmt == "1C":
            if mcs is None:
                mcs = next(m for m, row in sorted(phy.tbs_table("lte/tbs_1c").items()) if row[0] == len(sib))
            dci = dci_1c(n_rb, first, count, mcs, gap)
        else:
            if mcs is None:
                mcs = next(m for m, row in sorted(phy.tbs_table().items()) if row[1] == len(sib))
            dci = dci_1a(n_rb, first, count, mcs, rv, 0, int(distributed), gap, duplex)
    grids = []
    for f in range(frames):
        sfn = (sfn0 + f) % 1024
        for sf in range(10):
            on = sib is not None and sf == 5 and sfn % 2 == 0
            grids.append(subframe(pci, sf, sfn, n_rb, ports, cfi, phich_ng, dci if on else None, sib if on else None, rv,
                                  L=L, fmt=fmt, duplex=duplex, uldl=uldl, extended=extended, page=page, rnti=rnti, qm=qm))
    return modulate(np.concatenate(grids, axis=1), nfft)

def channel(y, gains=None, cfo=0.0, fs=None, delay=0, snr_db=None, seed=0):
    """The ports' samples (ports, n) through a flat gain each, summed; then a carrier offset [Hz at fs], `delay` samples of
    noise before, and noise at snr_db (per sample, of the summed signal)"""
    rng = np.random.default_rng(seed)
    ports = len(y)
    if gains is None:
        gains = np.exp(2j*np.pi*rng.random(ports))*(0.6 + 0.4*rng.random(ports))
    x = np.sum(np.asarray(gains)[:, None]*y, axis=0)
    x = np.concatenate((np.zeros(delay, complex), x))
    if cfo:
        x = x*np.exp(2j*np.pi*cfo*np.arange(len(x))/fs)
    if snr_db is not None:
        p = np.mean(np.abs(x[delay:])**2)
        n = np.sqrt(p/10**(snr_db/10)/2)
        x = x + n*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64)
