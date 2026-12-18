"""An MF-TDMA network whose burst time plan comes over the air: DVB-RCS2

    python examples/mftdma.py

The hub's forward link (DVB-S2) carries the plan as tables in GSE packets (SCT: superframes and their frames, FCT2: each
frame's carriers and timeslots, BCT: each burst type, TBTP2: which terminal has which slot) and the network clock (NCR
packets, each the time of an earlier PL frame's start). The terminals' bursts (profile/dvbrcs2/return: two carriers, two
of the standard's reference waveforms) go where the plan says.

The receiver reads the forward link (profile/dvbrcs2/forward), builds the plan and the clock from its messages
(rp.plan.builder("dvbrcs2/forward"), a definition), and gives both to the return link's burst step: every burst is cut on
its carrier, loaded with its slot's waveform, decoded, and named by its slot and terminal. The return path's delay is not
told: the bursts' own unique words pull the clock onto it. Without the forward link, a plan can be learned from the
bursts themselves (rp.analysis.burst.learn_plan), and check_plan says how well it explains them.
"""
import json
import tempfile
from pathlib import Path

import numpy as np

import rpps as rp

N0, DELAY = 10**9, 1e-4 # The NCR when both captures start; the return path's delay, unknown to the receiver [s]
FS = 4e6

# The hub's plan, written by its axes: 13 ms of 0.65 ms slots on two 500 kBd carriers. Waveform 3 is 1.1 ms, 13 is 3.3 ms
PLAN = {
    "period": 0.013, "slot": 0.00065,
    "types": {"1": {"slots": 2, "offset": 1e-4, "fields": {"waveform": 3, "content": 4}},
              "2": {"slots": 6, "offset": 1e-4, "fields": {"waveform": 13, "content": 4}}},
    "grids": [{"f": [-700e3, 700e3], "symbol_rate": 500e3, "bw": 700e3, "layout": ["1*10", "2*3"]}],
}

def define(folder, name, obj):
    """A plan definition of our own, as plan/example/<name>.json of a config folder"""
    path = Path(folder)/"plan"/"example"
    path.mkdir(parents=True, exist_ok=True)
    (path/f"{name}.json").write_text(json.dumps({k: v for k, v in obj.items() if k != "base"}))
    return f"example/{name}"

def network(rng, folder, periods=4, frames=6):
    """(forward link samples, return link samples, [(window, terminal, payload)] sent)"""
    plan = rp.plan.load(define(folder, "hub", PLAN))
    s = plan.sequences[0]
    s.start, s.count = N0 + 27000, 100
    sent = []
    for k in range(periods): # Every slot to a terminal, in that superframe's TBTP2
        ws = plan.windows(s.start + k*s.duration, s.start + (k + 1)*s.duration)
        slots = {}
        for w in ws:
            term = int(rng.integers(1, 250))
            size = rp.profile.load("dvbrcs2/return", waveform=plan.tx_types[w.tx_type].fields["waveform"]).params["bytes"]
            sent.append((w, term, rng.integers(0, 2, size*8 - 32).astype(bool)))
            slots[w.slot] = term
        plan.assign(0, ws[0].superframe, 0, [(slots[j], 0) for j in sorted(slots)])
    sent.sort(key=lambda t: t[0].burst)
    # The return link: each terminal's burst on its slot, the path's delay late
    tx = rp.profile.load("dvbrcs2/return", Fs=FS, plan=define(folder, "placed", plan.definition())).tx()
    tx.burst_tx.origin = N0 - DELAY*27e6
    parts = []
    for w, _, bits in sent:
        out = tx(rp.Data(bits, sps=1), fields={"superframe": w.superframe, "frame": w.frame, "slot": w.slot})
        if out is not None:
            parts.append(np.asarray(out.data))
    xr = np.concatenate(parts + [np.asarray(tx.flush().data), np.zeros(8000)])
    xr = (xr + 0.02*(rng.normal(size=len(xr)) + 1j*rng.normal(size=len(xr)))).astype(np.complex64)
    # The forward link: the tables in every frame, frame k's NCR packet the NCR of frame k-2's start
    dfl = rp.profile.table("dvbs2/modcod").row({"modcod": 4, "short": 0, "pilots": 1})["kbch"] - 80
    hub = rp.plan.builder("dvbrcs2/forward") # (its definition both ways: the tables and NCR packets sent)
    tables = hub.tables(plan, network_id=7, superframes=[(0, s.count + k) for k in range(periods)])
    fwd = rp.profile.load("dvbs2/normal")
    gse = rp.link.Encapsulation("gse")
    def send(sof):
        fields = []
        for k in range(frames):
            pdus = ([hub.reference(N0 + 27e6*sof[k - 2]/4e6)] if k >= 2 else []) + tables
            fields.append(np.unpackbits(np.frombuffer(gse.pack([(data, {"protocol": proto}) for proto, data in pdus], dfl//8)[0], np.uint8)).astype(bool))
        return fwd.tx()(rp.Data(np.concatenate(fields), Fs=1e6, sps=1, flush=True), fields=[{"modcod": 4, "pilots": 1}]*frames)
    o = send([0]*frames)
    sof = [o.meta.delay*4e6 + k*(90 + 360*90 + 22*36)*4 for k in range(frames)] # (QPSK, pilots: a frame's samples)
    xf = np.asarray(send(sof).data)
    xf = (xf*np.exp(0.7j) + 0.05*(rng.normal(size=len(xf)) + 1j*rng.normal(size=len(xf)))).astype(np.complex64)
    return xf, xr, sent

def decode(xr, plan, origin):
    """{payload: the fields of the burst it came in}"""
    carriers = [{"freq": f, "width": bw, "rate": rate} for f, (bw, rate) in plan.carriers().items()]
    rx = rp.profile.load("dvbrcs2/return", Fs=FS, carriers=carriers).rx()
    rx.burst.control(plan=plan, origin=origin)
    got = {}
    for blk in rp.source.Memory(xr, Fs=FS)(1 << 15):
        blk + rx
        for m in rx.take_messages():
            if m.crc_ok:
                got[m.payload] = m.fields["burst"]
    return got

def main():
    with tempfile.TemporaryDirectory() as folder:
        rp.add_config_path(folder)
        try:
            run(folder)
        finally:
            rp._config.remove_config_path(folder)

def run(folder):
    rng = np.random.default_rng(1)
    xf, xr, sent = network(rng, folder)

    fwd, b = rp.profile.load("dvbrcs2/forward").rx(), rp.plan.builder("dvbrcs2/forward")
    for blk in rp.source.Memory(xf, Fs=4e6, sps=4)(1 << 16):
        blk + fwd
        for m in fwd.take_messages():
            b.feed(m)
    print(f"forward link: {b.plan}; NCR at t=0 {b.clock(0) - N0:+.0f} ticks from the hub's (its filters' delay)")

    got = decode(xr, b.plan, b.clock(0))
    assert len(got) == len(sent)
    for w, term, bits in sent:
        g = got[np.packbits(bits).tobytes()]
        assert (g["superframe"], g["slot"], g["assignment"]) == (w.superframe, w.slot, term)
    print(f"return link, plan from the air: {len(got)} of {len(sent)} bursts, each in its slot, named by its terminal")

    C = [{"freq": f, "width": 700e3, "rate": 500e3} for f in (-700e3, 700e3)]
    bursts = rp.Data(xr, Fs=FS, flush=True) + rp.sync.Bursts(carriers=C, sps=4, factor=4, win=16, min_s=0.2e-3)
    learned = rp.analysis.burst.learn_plan(bursts, carriers=C)
    check = rp.analysis.burst.check_plan(learned.plan, bursts)
    print(f"a plan learned from the bursts alone: {learned}; against them: {check}")
    assert check.explained > 0.9

if __name__ == "__main__":
    main()
