"""rp.profile.unreachable: why a blind search never names a profile"""
import json

import rpps as rp


def test_the_reasons(tmp_path, config_layer):
    d = tmp_path/"profile"/"own"
    d.mkdir(parents=True)
    steps = [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4}, {"sync": "timing"},
             {"sync": "carrier", "order": 4, "constellation": "qpsk"}, {"symbol": "constellation", "name": "qpsk"}]
    (d/"open.json").write_text(json.dumps({"requires": {"baud": None, "Fs": "baud*4"}, "steps": steps}))
    (d/"off.json").write_text(json.dumps({"identify": False, "steps": steps}))
    config_layer(tmp_path)
    assert "rate open" in rp.profile.unreachable("own/open")
    assert rp.profile.unreachable("own/off") == 'it says "identify": false'
    assert rp.profile.unreachable("dvbs/qpsk_3_4") is None and rp.profile.unreachable("lte/downlink") is None
    r = rp.profile.check("own/open")
    assert "rate open" in r.unreachable and "never names it" in r.text() 
    assert len(r.warnings) == 1 and "requires says no bw" in r.warnings[0]
