"""Frames run together (rpps.profile.batch) give what each gives alone, whatever their settings"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.data import Data
from rpps.errors import ConfigError
from rpps.profile.batch import Frames, alone, apply

NFFT = {6: 128, 25: 512}
DIVERSITY = {1: "single", 2: "alamouti_columns", 4: "alamouti_switched"}

def _chain(rx, branch, params):
    """The branch's steps (those before its code and link) built with `params` ({step: {parameter: value}})"""
    runner = rx.chains[branch]
    out = []
    for slot in runner.slots:
        if slot.step.id in params:
            runner.apply_params(slot, params[slot.step.id], 1 << 60)
        out.append((slot.how, slot.op))
    return out

def _grid(frames, n, ports, seed):
    rng = np.random.default_rng(seed)
    c = lambda *s: (rng.standard_normal(s) + 1j*rng.standard_normal(s)).astype(np.complex64)
    x = c(frames*n)
    return alone(Data(x, Fs=1e6, sps=1, flush=True), x, c(frames*n, 1, ports))

def _compare(chains, data):
    n = len(data)//len(chains)
    got, lengths, steps = Frames()(chains, data)
    assert steps >= 4
    at = 0
    for f, chain in enumerate(chains):
        d = alone(data, data.data[f*n:(f + 1)*n], data.csi[f*n:(f + 1)*n])
        for how, op in chain[:steps]:
            d = apply(d, how, op)
        assert len(d) == lengths[f]
        np.testing.assert_allclose(got.data[at:at + len(d)], d.data, rtol=1e-5, atol=1e-5)
        at += len(d)
    assert at == len(got)

@pytest.mark.parametrize("n_rb", [6, 25])
@pytest.mark.parametrize("ports", [1, 2, 4])
def test_lte_control_chains(n_rb, ports):
    rx = rp.profile.load("lte/downlink", n_rb=n_rb).rx()
    frame = 14*NFFT[n_rb]
    for branch, ids in (("pcfich", ("pf_ports", "pf_cells", "pf_div", "pf_scr")), ("pdcch", ("ports", "cells", "div", "scr"))):
        sub, cells, div, scr = ids
        chains = []
        for sf, symbols, short in [(0, 1, 0), (1, 2, 0), (5, 3, 0), (6, 2, 1), (0, 1, 0), (9, 3, 0)]:
            params = {sub: {"ports": ports}, cells: {"args.pci": 77, "args.ports": ports}, div: {"name": DIVERSITY[ports]},
                      scr: {"args.pci": 77, "args.ns": 2*sf}}
            if branch == "pdcch":
                symbols += n_rb <= 10
                params[cells].update({"args.symbols": symbols, "args.short": short})
                params["order"] = {"args.pci": 77, "args.symbols": symbols, "args.short": short, "args.ports": ports}
            chain = _chain(rx, branch, params)
            if branch == "pdcch": # (the interleaver's size is the control region's, which the order says)
                d = alone(_grid(1, frame, 4, 0), np.zeros(frame, np.complex64), np.ones((frame, 1, 4), np.complex64))
                for how, op in chain[:4]:
                    d = apply(d, how, op)
                chain = _chain(rx, branch, {"regs": {"args.pci": 77, "args.length": len(d)//4}})
            chains.append(chain)
        _compare(chains, _grid(len(chains), frame, 4, 1))

def test_an_operator_that_does_more_than_move_is_refused(monkeypatch):
    mapper = next(s.op for s in rp.profile.load("lte/downlink", n_rb=6).rx().chains["pdcch"].slots if s.step.id == "qpsk")
    monkeypatch.setattr(type(mapper), "BATCH", "moves")
    x = np.full(8, 0.5 + 0.5j, np.complex64)
    with pytest.raises(ConfigError, match="more than move"):
        Frames()([[("/", mapper)]], Data(x, Fs=1e6, sps=1, flush=True))
