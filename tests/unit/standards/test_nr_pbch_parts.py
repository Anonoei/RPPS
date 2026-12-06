"""The parts of NR's PBCH as definitions, each against support.gridref.nr.phy, the oracle they replace"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import Digital, dtype
from rpps.base.types import Category, Rep
from support.gridref.nr import phy


def bits(x):
    d = rp.Data(np.asarray(x, bool), flush=True)
    return d.derive(d.data, Category.CODE, dtype.BITS, Digital, {}, rep=Rep.CHANNEL)


@pytest.mark.parametrize("pci", [0, 17, 503, 1007])
@pytest.mark.parametrize("sfn", [0, 5, 100, 733, 1023])
def test_the_payload_comes_out_as_the_old_decode_has_it(pci, sfn):
    """Unscrambled (by the SFN's two bits), deinterleaved and read as fields: the MIB, the SFN, the half frame, k_SSB's MSB"""
    rng = np.random.default_rng(pci + sfn)
    mib = phy.build_mib(scs_common=int(rng.integers(0, 2)), k_ssb=int(rng.integers(0, 16)), dmrs_pos=int(rng.integers(2, 4)),
                        coreset0=int(rng.integers(0, 15)), ss0=int(rng.integers(0, 16)), barred=int(rng.integers(0, 2)),
                        intra_freq=int(rng.integers(0, 2)))
    hrf, msb = int(rng.integers(0, 2)), int(rng.integers(0, 2))
    sent = phy.payload_encode(mib, sfn, hrf, 16*msb, pci)
    v = (sfn >> 1) & 3
    d = bits(sent) / rp.code.scram.load("additive/nr_pbch_payload", pci=pci, v=v) / rp.code.load("interleave/block/nr_pbch_payload")
    fields, _ = rp.link.load("header/nr_pbch_payload").parse(np.asarray(d.data, bool))
    want = phy.parse_mib(mib)
    assert (fields["scs_common"], fields["k_ssb_lsb"], fields["dmrs_pos"] + 2, fields["coreset0"], fields["ss0"], fields["barred"],
            fields["intra_freq"]) == (want["scs_common"], want["k_ssb_lsb"], want["dmrs_pos"], want["coreset0"], want["ss0"],
                                      want["barred"], want["intra_freq"])
    assert fields["sfn_hi"]*16 + fields["sfn_lo"] == sfn and fields["hrf"] == hrf and fields["k_ssb_msb"] == msb
    assert (fields["sfn_lo"] >> 1) & 3 == v # (what lets a receiver that does not know v check its guess)


@pytest.mark.parametrize("pci", [0, 1, 2, 3, 17, 503, 1007])
@pytest.mark.parametrize("ibar", range(8))
def test_the_ssb_map_has_the_old_pbch_and_dmrs_cells_and_values(pci, ibar):
    m = rp.symbol.load_map("nr/ssb", pci=pci, ibar=ibar)
    pk, pl, dk, dl = phy.ssb_map(pci)
    assert [(int(i), l) for l in range(4) for i in m.symbol(l).data] == list(zip(pk.tolist(), pl.tolist()))
    pilots = [(int(i), l) for l in range(4) for i in m.symbol(l).pilots]
    assert pilots == list(zip(dk.tolist(), dl.tolist()))
    values = np.concatenate([m.symbol(l).values[m.symbol(l).pilots] for l in range(4)])
    assert np.allclose(values, phy.pbch_dmrs(pci, ibar), atol=1e-12)
