"""A test-only step: the NR beacon with the old PBCH read as its `confirm` (a profile builds the confirm by generic steps),
so the old grid and channels can be fed by it. Registered as `{"sync": "nr_beacon_old_pbch"}`."""
import numpy as np

import rpps as rp
from support.gridref import nr
from rpps.base.types import Rep
from rpps.profile.steps import register_step
from rpps.profile.steps._core import STAGE, _given


def confirm(samples, pci, nfft):
    """The block's index and half frame, and the common spacing, as the old PBCH read gives them (from the carriers of the
    block's four symbols, the window started a quarter of the prefix early)"""
    cp = nfft*144//2048
    early = cp//4
    k = np.arange(-120, 120)
    turn = np.exp(2j*np.pi*k*early/nfft)
    cells = np.array([np.fft.fft(samples[s*(nfft + cp) + cp - early:s*(nfft + cp) + cp - early + nfft])[k % nfft]*turn
                      for s in range(4)])
    got = nr.phy.read_pbch(cells, pci)
    if got is None:
        return None
    return {"i_ssb": got["i_ssb"], "hrf": got["hrf"], "scs_common": 30e3 if nr.phy.parse_mib(got["mib"])["scs_common"] else 15e3}


if "nr_beacon_old_pbch" not in rp.profile.steps.REGISTRY["sync"]:
    @register_step("sync", "nr_beacon_old_pbch", keys={"id": "str", "offset": "float", "span": "float", "fc": "float",
                                                       "scs": "float", "pattern": "str", "resolution": "float"})
    def _beacon(kind, spec, rep, ctx):
        scs = spec.get("scs", 15e3)
        return [(STAGE, rp.sync.Beacon(rp.sync.load_beacon("nr", scs=scs), name=spec.get("id", "cell"), confirm=confirm,
                                       acquire=0.065, lose=8, gate=0.25, resolution=4e3 if scs == 15e3 else 8e3,
                                       **_given(spec, ("offset", "span", "fc", "pattern"))))], [], Rep.SAMPLES
