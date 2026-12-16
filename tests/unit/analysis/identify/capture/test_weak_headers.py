"""A header that is only a short code read within errors (DVB-S2's PLS) is no evidence when a real check lies behind it"""
import rpps as rp
from rpps.analysis.identify.capture import _framed


def test_a_physical_header_passing_does_not_verify_a_profile_with_a_check_behind_it():
    dvbs2 = rp.profile.load("dvbs2/normal")
    assert _framed._weak(dvbs2) == ("pls",)
    # what a noise capture of another standard looks like to it: the PLS code reads 10 of 15, the BBHEADER's CRC never passes
    chk = {"pls": (10, 5), "bbheader": (0, 4)}
    ver, ref = _framed.evidence(chk, _framed._weak(dvbs2))
    assert ver == [] and ref == ["bbheader"]
    assert _framed.evidence(chk)[0] == ["pls"] # (counted alone, as it was, the PLS verified it)


def test_the_check_behind_it_verifies():
    dvbs2 = rp.profile.load("dvbs2/normal")
    ver, ref = _framed.evidence({"pls": (9, 1), "bbheader": (8, 1)}, _framed._weak(dvbs2))
    assert ver == ["bbheader"] and ref == []


def test_a_profile_with_nothing_but_a_physical_header_is_verified_by_it():
    prof = type("P", (), {"obj": {"steps": [{"sync": "find_word", "header": "x"}, {"symbol": "header", "id": "h", "name": "x"}]}})()
    assert _framed._weak(prof) == ()
    assert _framed.evidence({"h": (5, 1)}, _framed._weak(prof))[0] == ["h"]


def test_a_failing_physical_header_still_refutes():
    dvbs2 = rp.profile.load("dvbs2/normal")
    assert _framed.evidence({"pls": (0, 6)}, _framed._weak(dvbs2))[1] == ["pls"]
