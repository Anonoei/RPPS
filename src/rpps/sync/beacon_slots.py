"""Beacon tracking in slots, through a Doppler: what follows a beacon's acquisition when the frame is not found by the beacon alone

A block of synchronization and broadcast symbols (the symbols of the definition's map) repeats, but where in the frame it is,
which half frame and which candidate position, a read of the block says (NR: the SS/PBCH block, every 20 ms, and its PBCH).
After acquiring (rpps.sync.beacon) a lock is finished here:

- each block's two measures of the residual carrier offset: the phase from the primary to the secondary (little noise, but moved
  by a phase of the carrier at each symbol's start where the cell gives one, NR 38.211 5.4: a constant for a cell, its bias) and the cyclic prefixes (few samples: noisy,
  but that phase cannot move them); the bias is their difference, averaged, and with `fc` (the block's absolute frequency) one of
  two: none, or what the upconversion phase gives at `fc`;
- the clock's rate, from the blocks' positions, and the offset's rate, from their offsets;
- the block's index and half frame, from `confirm` (a function of the block's samples, its symbols with their prefixes, the
  cell's identity and the FFT size, giving {"block", "half", "scs"} (`scs`: the other channels' subcarrier spacing), or None:
  a profile's read of the block), which place the frame by the definition's `patterns` and `frame`.

Tracking: every block, its primary's timing error and its offset (the bias kept up to date) drive two loops of the second order:
time (the next slot's start and the clock's rate) and frequency (the offset and its rate). Between blocks the offset follows its
rate, the derotation's phase continuous. With no Doppler the rates stay near zero. Out come whole slots from the start of the frame
that held the first block, each started at the nearest sample to where the clock puts it, and for each slot of the common spacing
(the confirm's `scs`) the fields `slot` (in its frame), `f` (its frame's count), the identity, and where the block is among its symbols
(`block_first`, `block_end`, `block_low`, `block_high`, -1 and 0 where none), `phase` (1: the cell gives each symbol the phase of the carrier
at its start: found against the cyclic prefixes, with `fc`), `frame` (the slot's count: a profile's branches start a
frame at each) and `blk_start`, `blk_end` (the block's samples within the slot, -1 where none).
"""
from types import SimpleNamespace

import numpy as np
from pysdrlib import units

from .. import _strings
from ..base.control import anchor, publish
from ..errors import ConfigError
from ..math.fft import fft
from . import settings

_s = _strings.of(__name__)


def _geo(spec, nfft, mu):
    """The slot of a numerology at an FFT size: its length, symbol starts (the useful part's first sample), prefix"""
    s = spec.slot
    cp = int(round(nfft*s["cp"]/s["ref"]))
    long = cp + int(round(nfft*(s["long"] << mu)/s["ref"]))
    every = s["long_every"][mu]
    out, pos = [], 0
    for l in range(s["symbols"]):
        c = long if l % every == 0 else cp
        out.append(pos + c)
        pos += c + nfft
    return SimpleNamespace(len=pos, starts=np.array(out), cp=cp, nfft=nfft)

def _mu(spec, scs):
    mu = int(round(np.log2(float(scs)/spec.slot["scs"])))
    if abs(spec.slot["scs"]*(1 << mu) - scs) > 1 or not 0 <= mu < len(spec.slot["long_every"]):
        raise ConfigError(_s.beacon_subcarrier_spacing(spec_name=spec.name, units_format_scs=units.format(scs, 'Hz')))
    return mu

def pattern_of(spec, name, mu):
    """The candidate-block pattern (a key of the definition's `patterns`) of the name ("auto": the definition's for the numerology)"""
    if name == "auto":
        name = spec.auto[str(mu)]
    if spec.patterns.get(name, {}).get("mu") != mu:
        raise ConfigError(_s.beacon_pattern_at_have(spec_name=spec.name, name=name, units_format_spec=units.format(spec.scs, 'Hz'), list_spec_patterns=list(spec.patterns)))
    return name

def place(spec, pattern, index):
    """(slot in the half frame, first symbol in it) of candidate block `index`"""
    p = spec.patterns[pattern]
    first = p["first"]
    return divmod(first[index % len(first)] + p["period"]*(index//len(first)), spec.slot["symbols"])

def _snap(raw, span, fc):
    """The cell's bias from its running average: with fc, the nearer of none and the upconversion phase's"""
    if not fc:
        return (raw/abs(raw) if abs(raw) > 0 else 1.0 + 0j), None
    term = np.exp(-2j*np.pi*((fc*span) % 1.0))
    applied = abs(raw - term) < abs(raw - 1.0)
    return (term if applied else 1.0 + 0j), bool(applied)

def measure(y, p, geo, V, h, hyp2, ramp_of=None):
    """At the primary whose useful part starts at y[p]: (the secondary's blind hypothesis, (phase primary-to-secondary, offset
    from the prefixes, span), the secondary's correlation for `hyp2`, the block's samples) or None"""
    nfft, cp = geo.n_fft, V.cp
    step = nfft + cp # (no longer prefix falls among a block's symbols, in any pattern)
    early = cp//4
    carriers = V.map.active
    turn = np.exp(2j*np.pi*carriers*early/nfft)
    Y = []
    count, apart = V.map.frame, V.s_sym - V.p_sym # (the block's symbols; from the primary to the secondary)
    for s in range(count):
        a = p + s*step - early
        if a < 0 or a + nfft > len(y):
            return None
        Y.append(fft(y[a:a + nfft])[V.map.bins]*turn)
    Y = np.array(Y)
    sel = V.pilot_idx
    est = Y[0, sel]*np.conj(V.known[h])
    z = Y[apart, sel]*np.conj(est)
    norm = np.sqrt(np.sum(np.abs(z)**2)*len(z) + 1e-30)
    blind = int(np.argmax(np.abs(V.table(h) @ z)))
    sss = V.secondary_values(h, hyp2, 0)
    metric = float(np.abs(sss @ z)/norm)
    acc = 0j
    for k in range(count):
        u = p + k*step
        acc += np.sum(y[u - cp:u]*np.conj(y[u - cp + nfft:u + nfft]))
    fs = geo.fs
    f_cp = float(-np.angle(acc)/(2*np.pi*nfft/fs))
    ph = float(np.angle(np.sum(z*sss)))
    return blind//V.cycle, (ph, f_cp, apart*step/fs), metric, y[p - cp:p - cp + count*step].copy() # (the block's samples, prefixes and all)

def _bias(meas):
    ph, f_cp, span = meas
    return np.exp(1j*(ph - 2*np.pi*f_cp*span))

def _offset(meas, bias):
    ph, _, span = meas
    return float(np.angle(np.exp(1j*ph)*np.conj(bias))/(2*np.pi*span))

def finish(x, fs, geo, V, name, h, hyp2, pos, off, corr, opts, ramp):
    """The lock of a tracker in slots from the blocks found (see the module), or None where the block is not read"""
    spec = geo.spec
    nfft = geo.n_fft
    mu = _mu(spec, spec.scs)
    pattern = pattern_of(spec, opts.pattern, mu)
    Pf = float(V.period)
    y = x*ramp(len(x), 0.0, off/fs)
    blocks = []
    for p in pos:
        m = measure(y, p, geo, V, h, hyp2)
        if m is not None and m[0] == hyp2:
            blocks.append((p, m))
    if len(blocks) < 2:
        return None
    sss = float(np.mean([m[2] for _, m in blocks]))
    if sss < settings.beacon.SECONDARY_MIN: # (no cell: not worth reading its block)
        return None
    p0 = np.array([p for p, _ in blocks], float)
    raw = np.mean([_bias(m[1]) for _, m in blocks])
    raw = raw/abs(raw) if abs(raw) > 0 else 1.0 + 0j
    bias, applied = _snap(raw, blocks[0][1][1][2], opts.fc)
    dfs = np.array([_offset(m[1], bias) for _, m in blocks])
    k = np.round((p0 - p0[0])/Pf)
    scale = float(np.polyfit(k, p0, 1)[0]/Pf) if len(set(k)) > 1 else 1.0
    tt = p0/fs
    f0 = off + float(np.mean(dfs))
    rate = float(np.polyfit(tt, dfs, 1)[0]) if len(blocks) >= 5 else 0.0 # (a few blocks: noise; the loop finds it)
    ident = spec.identify(h, hyp2)
    got = None
    for _, m in blocks[::-1]: # The last block whose read checks says which block this is, and the channels' spacing
        got = opts.confirm(m[3], ident, nfft) if opts.confirm is not None else None
        if got is not None:
            break
    if got is None:
        return None
    index, half = int(got["block"]), int(got["half"])
    scs_frame = float(got["scs"])
    g = _geo(spec, nfft, mu)
    slot, l0 = place(spec, pattern, index)
    slot_of = (spec.frame["half"] << mu)*half + slot
    frame0 = p0[0] - g.starts[l0]*scale - slot_of*g.len*scale # The frame start of the first block's frame
    tm = float(np.mean(tt))
    return SimpleNamespace(hyp1=h, hyp2=hyp2, ident=ident, variant=name, f=f0 + rate*(frame0/fs - tm), start=float(frame0),
                           corr=float(np.median(corr)), sss=sss, signals=list(pos),
                           tmpl=V.templates[h], T=float(frame0), scale=scale, rate=rate, phase=0.0, slot=0, miss=0, metric=0.0,
                           bias=bias, raw=raw, applied=applied, block_index=index, half=half, l0=l0, slot_of=slot_of, pattern=pattern,
                           scs_frame=scs_frame, power=0.0, cycle=1, period=Pf)

def block_place(spec, pattern, index, half, count, mu_b, mu, nfft_b, nfft):
    """Where block `index` (of `count` symbols) of half frame `half` is: its subframe, and the symbols of the channels' grid it overlaps, counted through
    the subframe (first, one past the last)"""
    slot, l0 = place(spec, pattern, index)
    slot += (spec.frame["half"] << mu_b)*half
    subframe, within = divmod(slot, 1 << mu_b)
    gs = _geo(spec, nfft_b, mu_b)
    at = within*gs.len + int(gs.starts[l0])
    begin, end = at - gs.cp, at + (count - 1)*(nfft_b + gs.cp) + nfft_b # (the block's samples)
    gc = _geo(spec, nfft, mu)
    st = np.concatenate([s*gc.len + gc.starts for s in range(1 << mu)])
    lead = gc.cp
    hit = np.nonzero((st + nfft > begin + lead//2) & (st - lead < end - lead//2))[0]
    return subframe, int(hit[0]), int(hit[-1]) + 1, int(begin), int(end)


def step(self, x, st, meta, geo, ramp_of, find):
    """One block of a Beacon that tracks in slots (the stream's side of the module)"""
    spec = self.spec
    mu = _mu(spec, spec.scs)
    S = _geo(spec, geo.n_fft, mu).len
    out, made = [], 0
    for seg, lk, at, slots in _slots(self, x, st, meta, geo, ramp_of, find):
        if seg is None: # missed: zeros
            out.append(np.zeros(slots*S, np.complex64))
            made += slots*S
        else:
            _publish(meta, self, st, spec, lk, mu, S, at, made)
            out.append(seg)
            made += S
    meta.stream.est[self.name] = {k: v for k, v in st.est.items() if k != "next"}
    return np.concatenate(out) if out else np.asarray(x)[:0].astype(np.complex64)

def frames(self, x, st, meta, geo, ramp_of, find):
    """What `step` finds in a block as whole slots of the common spacing: (samples (F, n), {field: (F,)} as published for
    each, their input positions (F,), the frames missed before each (F,)). Nothing is published or anchored"""
    spec = self.spec
    mu = _mu(spec, spec.scs)
    S = _geo(spec, geo.n_fft, mu).len
    samples, fields, ats, missed, size = [], [], [], [], 0
    for seg, lk, at, slots in _slots(self, x, st, meta, geo, ramp_of, find):
        if seg is None:
            st.part = None
            if st.lock_size:
                st.lost += slots*S//st.lock_size # (kept until a frame follows, whatever block it is in)
            continue
        c = 1 << max(mu - lk.mu_c, 0) # slots of the block's spacing a frame takes
        size = st.lock_size = S*c if lk.mu_c <= mu else S >> (lk.mu_c - mu)
        parts = list(_fields(spec, lk, mu, S, at))
        if lk.mu_c <= mu:
            if parts:
                st.part = ([], parts[0]) # (a frame starts here)
            if st.part is None:
                continue
            st.part[0].append(seg)
            if len(st.part[0]) < c:
                continue
            ready = [(np.concatenate(st.part[0]), st.part[1])]
            st.part = None
        else:
            ready = [(seg[j*size:(j + 1)*size], part) for j, part in enumerate(parts)]
        for y, (_, said, here, _) in ready:
            samples.append(y)
            fields.append(said)
            ats.append(here)
            missed.append(st.lost)
            st.lost = 0
    meta.stream.est[self.name] = {k: v for k, v in st.est.items() if k != "next"}
    columns = {k: np.array([f[k] for f in fields]) for k in fields[0]} if fields else {}
    stacked = np.stack(samples) if samples else np.zeros((0, size), np.complex64)
    return stacked, columns, np.array(ats, np.int64), np.array(missed, np.int64)

def _slots(self, x, st, meta, geo, ramp_of, find):
    """The tracking over a block: (slot derotated, lock, input position, 0) for each slot of the block's spacing, or
    (None, None, 0, n) for n slots missed before one acquired again. The lock goes on when asked for the next"""
    spec = self.spec
    fs = meta.Fs
    nfft = geo.n_fft
    mu = _mu(spec, spec.scs)
    g = _geo(spec, nfft, mu)
    S = g.len
    x = np.asarray(x).astype(np.complex64)
    if st.buf is None:
        st.buf, st.base = x[:0], meta.pos
    st.buf = np.concatenate((st.buf, x))
    per = (int(round(spec.period*1000)) << mu) # slots a period
    V = next(iter(geo.variants.values()))
    while True:
        if st.lock is None:
            n = int(self.acquire*fs)
            if len(st.buf) < n and not meta.flush:
                break
            if len(st.buf) < 2*spec.period*fs:
                break
            lock = self._acquire(st.buf[:n].astype(np.complex128), fs, geo)
            if lock is None:
                keep = int(spec.period*fs)
                drop = max(len(st.buf) - keep, 0) if len(st.buf) >= n else 0
                st.buf, st.base = st.buf[drop:], st.base + drop
                if len(st.buf) < n:
                    break
                continue
            lock.T += st.base
            if st.est.get("next") is not None: # Acquired again: zeros for what was missed, a whole number of periods
                gap = max(int(round((lock.T - st.est["next"])/S/per))*per, 0)
                st.slots_out += gap
                yield None, None, 0, gap
            while lock.T < st.base: # (a frame start before the buffer: the next frame that holds a block)
                lock.T += per*S*lock.scale
                lock.f += lock.rate*per*S*lock.scale/fs
            st.lock = lock
            mu_c = _mu(spec, lock.scs_frame)
            lock.mu_c, lock.nfft_c = mu_c, int(round(fs/lock.scs_frame))
            lock.block = block_place(spec, lock.pattern, lock.block_index, lock.half, V.map.frame, mu, mu_c, nfft, lock.nfft_c)
            lock.low, lock.high = int(V.map.active.min()), int(V.map.active.max()) + 1 # (the block's carriers)
            st.est.update({spec.fields["identity"]: lock.ident}, locked=True, acquired=st.est["acquired"] + 1,
                          block=lock.block_index, half=lock.half, scs=spec.scs, scs_frame=lock.scs_frame, pattern=lock.pattern)
        lk = st.lock
        a = int(round(lk.T)) - st.base
        need = a + S + 16
        if len(st.buf) < need:
            break
        # The slot derotated: the offset at its middle, linear across it, the phase continuous from slot to slot
        f_mid = lk.f + lk.rate*S/(2*fs)
        seg = (st.buf[a:a + S]*ramp_of(S, lk.phase, f_mid/fs)).astype(np.complex128)
        if lk.slot % per == lk.slot_of: # This slot holds the block: measure
            p = int(g.starts[lk.l0])
            r = find(seg, p, lk.tmpl, 6)
            m = measure(seg, r[0], geo, V, lk.hyp1, lk.hyp2) if r is not None else None
            if r is not None and r[1] >= self.gate and m is not None and m[2] > 0.3:
                e = r[0] - p # Samples late
                Tp = per*S # (samples between measurements)
                lk.T += 0.5*e
                lk.scale += 0.15*e/Tp
                b = lk.raw*0.9 + 0.1*_bias(m[1])
                lk.raw = b/abs(b) if abs(b) > 0 else lk.raw
                lk.bias, lk.applied = _snap(lk.raw, m[1][2], self.fc)
                ef = _offset(m[1], lk.bias)
                lk.f += 0.5*ef
                lk.rate += 0.15*ef/spec.period
                lk.miss, lk.metric = 0, r[1]
            else:
                lk.miss += 1
        yield seg.astype(np.complex64), lk, int(round(lk.T)), 0
        st.slots_out += 1
        L = S*lk.scale
        dt = L/fs
        lk.phase = (lk.phase + (lk.f + lk.rate*S/(2*fs))*(round(lk.T + L) - round(lk.T))/fs) % 1.0
        lk.f += lk.rate*dt
        lk.T += L
        lk.slot += 1
        st.est.update(slots=st.est["slots"] + 1, cfo=lk.f, rate=lk.rate, ppm=(lk.scale - 1)*1e6, metric=lk.metric, next=lk.T,
                      phase=lk.applied)
        drop = max(int(lk.T) - st.base - 64, 0)
        st.buf, st.base = st.buf[drop:], st.base + drop
        if lk.miss >= self.lose:
            st.lock = None
            st.est.update(locked=False, lost=st.est["lost"] + 1)


def _fields(spec, lk, mu, S, at):
    """For each slot of the channels' spacing that begins in the slot of the block's spacing at input position `at`:
    (its place among them, its fields, its input position, its samples there)"""
    subframe, first, end, b0, b1 = lk.block
    mu_c, nfft_c = lk.mu_c, lk.nfft_c
    n = lk.slot # (the slot's number from the frame's start, the block's spacing)
    if mu_c <= mu: # a common slot is several of these: one fields' set for it, from its first
        c = 1 << (mu - mu_c)
        if n % c:
            return
        parts, span = [(n//c, 0)], int(round(S*c*lk.scale))
    else: # several common slots in this one
        c = 1 << (mu_c - mu)
        parts, span = [(n*c + j, j) for j in range(c)], int(round(S*lk.scale/c))
    per_sf = int(round(spec.period/spec.frame["subframe"]))
    per_frame = spec.frame["subframes"]
    low, high = (v*(1 << mu)//(1 << mu_c) for v in (lk.low, lk.high))
    names, count = spec.fields, spec.slot["symbols"]
    slot_len = _geo(spec, nfft_c, mu_c).len
    for cs, j in parts:
        sub, s = divmod(cs, 1 << mu_c)
        fields = {names["index"]: cs % (per_frame << mu_c), "f": cs//(per_frame << mu_c), "frame": cs, names["identity"]: lk.ident,
                  "phase": 1 if lk.applied else 0, "block_first": -1, "block_end": -1, "block_low": 0, "block_high": 0,
                  "nfft_c": nfft_c, "mu_c": mu_c, "blk_start": -1, "blk_end": -1}
        # (a block lies within one slot of the channels' spacing: its samples there, where it is read from)
        if sub % per_sf == subframe and s*slot_len <= b0 and b1 <= (s + 1)*slot_len:
            fields.update(blk_start=b0 - s*slot_len, blk_end=b1 - s*slot_len)
        if sub % per_sf == subframe and 0 <= first < count*(s + 1) and end > count*s:
            fields.update(block_first=first - count*s, block_end=end - count*s, block_low=nfft_c//2 + low, block_high=nfft_c//2 + high)
        yield j, fields, at + j*span, span

def _publish(meta, op, st, spec, lk, mu, S, at, made):
    """`_fields` published, each slot's from its place in the output"""
    mu_c = lk.mu_c
    out_span = S >> (mu_c - mu) if mu_c > mu else S << (mu - mu_c)
    for j, fields, here, span in _fields(spec, lk, mu, S, at):
        anchor(meta, op, here, made + j*out_span, rate=1.0/lk.scale)
        publish(meta, op, fields, at=here, out=made + j*out_span, span=span)
