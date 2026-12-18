"""A profile's and a system's "link" (config/link.json): what the shipped ones say, inheritance, and finding by it"""
import json

import pytest

import rpps as rp
from rpps import _config, cli
from rpps.errors import ConfigError


@pytest.fixture
def layer(tmp_path):
    def write(ref, obj):
        f = tmp_path / f"{ref}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(obj))
        return f
    rp.add_config_path(tmp_path)
    yield write
    _config.remove_config_path(tmp_path)


def shipped_profiles():
    return [f"{f}/{m}" for f, modes in rp.profile.ls().items() for m in modes if f != "template"]


def test_every_shipped_profile_says_every_field():
    fields = set(rp.links())
    lack = {n: sorted(fields - set(_config.link_of("profile", n))) for n in shipped_profiles()}
    assert not {n: v for n, v in lack.items() if v}, "give these a \"link\" (or a parent that has one)"


def test_every_shipped_system_says_every_field():
    fields = set(rp.links())
    names = [f"{c}/{n}" for c, ns in _config.ls("system").items() for n in ns]
    lack = {n: sorted(fields - set(_config.link_of("system", n))) for n in names}
    assert not {n: v for n, v in lack.items() if v}


def test_pairs_name_profiles_that_name_them_back():
    for name in shipped_profiles():
        for other in _config.link_of("profile", name).get("pairs", ()):
            assert _config.find("profile", other) is not None, f"{name} pairs with {other}, which is no profile"
            assert name in _config.link_of("profile", other).get("pairs", ()), f"{name} pairs with {other}, not the other way"


def test_a_value_is_in_known_values():
    for field, spec in rp.links().items():
        for value, v in spec["values"].items():
            assert set(v.get("in", ())) <= set(spec["values"]), f"{field} {value}"


@pytest.mark.parametrize("link,said", [
    ({"acess": "tdma"}, "no field 'acess'"),
    ({"access": "tmda"}, "link access is one or more of"),
    ({"access": ["tdm", "nope"]}, "link access is one or more of"),
    ({"role": []}, "link role is one or more of"),
    ({"pairs": [3]}, "list of profile names"),
    ("tdma", "is {field: value}"),
])
def test_what_is_wrong_is_said(link, said):
    with pytest.raises(ConfigError, match=said):
        _config.check_link(link, "profile x")


def test_a_profile_with_a_wrong_link_does_not_load(layer):
    layer("profile/mine/bad", {"extends": "dect/rfp", "link": {"duplex": "sometimes"}})
    with pytest.raises(ConfigError, match="link duplex"):
        rp.profile.load("mine/bad")


def test_a_child_changes_fields_of_its_parents(layer):
    layer("profile/mine/child", {"extends": "dect/rfp", "link": {"role": "peer", "pairs": None}})
    got = _config.link_of("profile", "mine/child")
    assert got == {"access": ["mf-tdma"], "role": ["peer"], "topology": ["star"], "adaptation": ["fixed"], "duplex": ["tdd"], "hopping": ["none"]}


def test_a_system_has_its_profiles_link_under_its_own(layer):
    layer("system/mine/own", {"title": "x", "features": {}, "profile": "dect/pp", "link": {"topology": "mesh"}})
    got = _config.link_of("system", "mine/own")
    assert got["role"] == ["return"] and got["topology"] == ["mesh"]


def test_info_says_it():
    assert rp.profile.info("dvbrcs2/return").link["pairs"] == ["dvbrcs2/forward"]


def test_linked_takes_every_field_given_and_any_value_of_one():
    got = rp.linked(access="tdma", role="return")["profile"]
    assert {"tetra/uplink_f", "dvbrcs2/return"} <= set(got) # (mf-tdma is in tdma)
    assert "tetra/downlink_f" not in got and "adsb/mode_s" not in got
    either = rp.linked(access=["cdma", "ofdma"])["profile"]
    assert {"gps/l1ca", "lte/downlink"} <= set(either)


def test_a_narrower_value_does_not_find_the_wider():
    got = rp.linked(access="mf-tdma")["profile"]
    assert "dvbrcs2/return" in got and "tetra/uplink_f" not in got


def test_linked_refuses_what_it_does_not_know():
    with pytest.raises(ConfigError, match="no link field"):
        rp.linked(acess="tdma")
    with pytest.raises(ConfigError, match="no link access"):
        rp.linked(access="tmda")


def test_a_users_link_json_adds_values(layer):
    layer("link", {"fields": {"access": {"values": {"sdma": {"comment": "by beam"}}}}})
    layer("profile/mine/beam", {"extends": "dect/rfp", "link": {"access": "sdma"}})
    assert "tdma" in rp.links()["access"]["values"]
    assert rp.linked(access="sdma") == {"profile": ["mine/beam"]}


def test_role_is_by_who_serves_whom():
    """Not uplink and downlink: HFDL calls aircraft to ground the downlink, UAT calls ground to aircraft the uplink"""
    assert _config.link_of("profile", "hfdl/aircraft")["role"] == ["return"]
    assert _config.link_of("profile", "uat/uplink")["role"] == ["forward"]


def test_hopping():
    got = rp.linked(hopping="in-packet")
    assert got == {"profile": ["link16/pulse"], "system": ["aviation_maritime/link16"]}
    assert "btbr/acl" in rp.linked(hopping="per-packet")["profile"]


def test_ls(capsys):
    assert cli.main(["ls", "--links"]) == 0
    out = capsys.readouterr().out
    assert "mf-tdma" in out and "point-to-point" in out
    assert cli.main(["ls", "--link", "access=mf-tdma", "--link", "role=return"]) == 0
    out = capsys.readouterr().out
    assert "dvbrcs2/return" in out and "dect/rfp" not in out
    assert cli.main(["ls", "--link", "topology=broadcast", "--tag", "aviation"]) == 0
    out = capsys.readouterr().out
    assert "adsb/mode_s" in out and "atsc/8vsb" not in out
    assert cli.main(["ls", "--link", "access"]) == 1
    assert "FIELD=VALUE" in capsys.readouterr().err
    assert cli.main(["ls", "--link", "access=tmda"]) == 1
    assert "no link access" in capsys.readouterr().err
