"""A profile's layers in one line (rp.profile.summary), and a signal's"""
from types import SimpleNamespace as Box

import pytest

import rpps as rp
from rpps.analysis.identify import CodeDetection
from rpps.analysis.identify.capture._result import SignalID, UNSOLVED, GUESS
from rpps.profile.describe import code, interleaver, modulation, of_demod, of_signal, placed


@pytest.mark.parametrize("name, said", [
    ("dvbs/qpsk_3_4", "RRC_0.35:QPSK_R090_CONJ:CONV_K7_3/4:INT_FORNEY_12.17:RS_204.188:SCR_DVB"),
    ("ccsds/tm_concat", "RRC_0.35:BPSK:CONV_K7_1/2:SCR_CCSDS:INT_I5:RS_255.223"),
    ("ax25/g3ruh9600", "RC_0.50:2FSK:G3RUH:NRZI:hdlc"),
    ("dvbs2/normal", "RRC_0.35:ACM:SCR_DVB-S2-PL:INT:LDPC:BCH:SCR_DVB-S2-BB"),
    ("acars/vhf", "AM:MSK"),                        # (MSK on an AM carrier, its phase turns no scramblers)
    ("efergy/e2", "2FSK:PULSE-CODED"),              # (on-off symbols behind a discriminator are FSK)
    ("adsb/mode_s", "OOK:MANCHESTER-THOMAS"),
    ("atsc/8vsb", "VSB:INT_FORNEY_52.4:RS_207.187:SCR_ATSC"),
    ("irig106/soqpsk_tg", "SOQPSK-TG"),
    ("ft8/standard", "8FSK:LDPC_174.91:CRC14-FT8"),
    ("vdes/ter", "RRC_0.30:PI/4-QPSK:SCR_VDES:TURBO"),
    ("nr/downlink", "OFDM:{SCR_NR-PBCH:POLAR:SCR_NR-PBCH-PAYLOAD:INT_BLOCK_32|SCR_NR-PDCCH:POLAR|SCR_NR-PDSCH:SEGMENTED}"), # (its codes are its transmit branches')
])
def test_a_profiles_layers(name, said):
    assert rp.profile.summary(name) == said


def test_every_shipped_profile_has_one():
    from rpps import _config
    empty = [n for group, names in _config.ls("profile").items() for leaf in names
             if not rp.profile.summary(n := f"{group}/{leaf}")]
    assert not empty


def test_an_inverted_spectrum_is_said_after_the_modulation():
    assert rp.profile.summary("dvbs/qpsk", inverted_spectrum=True).startswith("RRC_0.35:QPSK_R090_CONJ:Inverted:CONV_K7_1/2:")


@pytest.mark.parametrize("name, said", [
    ("qam/16qam", "16QAM"), ("qam/dvbt_16qam_alpha1", "16QAM"), ("psk/8psk", "8PSK"), ("psk/pi4_qpsk", "PI/4-QPSK"),
    ("qpsk", "QPSK"), ("ask/4level", "4ASK"), ("apsk/dvbs2x_4_12_16rbapsk", "32APSK"), ("apsk/dvbs2x_256apsk_20_30", "256APSK"),
])
def test_a_modulations_name(name, said):
    assert modulation(name) == said


@pytest.mark.parametrize("name, said", [
    ("rs/204_188", "RS_204.188"), ("product/tpc_64_57_sq", "TPC_64.57"), ("k7_171_133", "CONV_K7_1/2"),
    ("ldpc/dvbs2_64800_1_2", "LDPC_1/2"), ("ldpc/ft8_174_91", "LDPC_174.91"), ("bch/pocsag", "BCH_32.21"),
    ("golay/20_8", "GOLAY_20.8"), ("uep/ysf_fich", "CONV_K5"), ("concat/vdl3_vd", "LINEAR+RS_72.62"),
    ("product/dmr_bptc", "PRODUCT_15.11x13.9"), ("repeat/3", "REPEAT_3"), ("codebook/wmbus_3of6", "3OF6"),
    ("gps_lnav", "PARITY"), ("nobody/has_this", "NOBODY"),
])
def test_a_codes_name(name, said):
    assert code(name) == said


@pytest.mark.parametrize("spec, said", [
    ({"name": "forney/12_17"}, "INT_FORNEY_12.17"), ({"name": "forney/dab_time"}, "INT_CONV"),
    ({"name": "block/ccsds_rs", "args": {"depth": 4}}, "INT_I4"), ({"name": "block/dmr_bptc"}, "INT_BLOCK_196"),
    ({"name": "block/iridium_ring"}, "INT_BLOCK_864"), ({"name": "block/cdma2000_sync"}, "INT_BITREV_128"),
    ({"name": "block/lsb_first"}, "LSB-FIRST"), ({"name": None}, "INT"), ({"name": "block/nobody_has_this"}, "INT_BLOCK"),
])
def test_an_interleavers_name(spec, said):
    assert interleaver(spec) == said


def test_a_detection_without_a_profile():
    d = CodeDetection(found=True, mod="16qam", steps=[
        {"symbol": "constellation", "name": "qam/16qam"},
        {"code": "fec", "name": "product/tpc_64_57_sq"},
        {"code": "scramble", "name": "feedthrough/v35"},
        {"link": "framing", "name": "hdlc"}], inverted=True)
    assert d.summary("rrc/0p35") == "RRC_0.35:16QAM:Inverted:TPC_64.57:v.35:hdlc"
    assert CodeDetection().summary() is None


def _signal(*steps, det=None, fec=None):
    p = SignalID("signal 0", Box(mid=10e3, cf=437.5e6))
    for kind, what, status, detail in steps:
        p.add(kind, what, status, detail=detail)
    p.det, p.fec = det, fec
    return p


QPSK = Box(mod="qpsk", baud=1e6, beta=0.35, cfo=-10e3)


def test_a_signal_read_as_far_as_its_modulation():
    p = _signal(("acquire", "", "found", {}), ("payload", "", UNSOLVED, {}), det=QPSK)
    assert p.summary == "437.5000MHz:1MBd:RRC_0.35:QPSK:?" # (the frequency with the carrier offset on it)


def test_a_signal_decoded_but_not_solved_ends_in_a_question():
    fec = CodeDetection(found=True, mod="qpsk", steps=[{"code": "fec", "name": "k9_557_663_711/1_3"}])
    p = _signal(("acquire", "", "found", {}), ("payload", "", UNSOLVED, {}), det=QPSK, fec=fec)
    assert p.layers == "RRC_0.35:QPSK:CONV_K9_1/3:?"


def test_a_linear_reading_that_was_not_used_is_not_said():
    p = _signal(("waveform", "constant envelope", "found", {}),
                ("demodulate", "2-GFSK", GUESS, {"M": 2, "name": "2-GFSK", "baud": 250e3}),
                ("fec", "the code on the FSK symbols", UNSOLVED, {}),
                det=Box(mod="8psk", baud=250e3, beta=0.35, cfo=0.0))
    assert p.summary == "437.5100MHz:250kBd:2GFSK:?"


def test_bursts_that_did_not_demodulate_have_none():
    p = _signal(("waveform", "bursts", "found", {}), ("demodulate", "bursts", UNSOLVED, {}),
                det=Box(mod="32apsk", baud=133e3, beta=0.05, cfo=0.0))
    assert p.summary is None


def test_a_signal_nothing_was_read_from_has_none():
    assert SignalID().summary is None


def test_a_profile_that_cannot_be_loaded_here_is_left_out():
    p = SignalID("signal 0")
    p.profile_name = "mine/not_loaded_here"
    assert p.summary is None
    assert "mine/not_loaded_here" in p.text()
    assert p.to_dict()["summary"] is None
    assert CodeDetection(found=True, profile_name="mine/not_loaded_here").summary() is None


def test_a_demods():
    assert of_demod({"profile": "dvbs/qpsk", "inverted_spectrum": True}) == rp.profile.summary("dvbs/qpsk", True)
    assert of_demod({"profile": None}) is None
    unnamed = {"id": 1, "offset": 0.0, "width": 1e6, "demod": {"profile": None, "summary": "437.5000MHz:1MBd:QPSK:?"}}
    assert of_signal(unnamed, 437.5e6) == "437.5000MHz:1MBd:QPSK:?"
    assert of_demod({"profile": "no/such"}) is None
    assert of_demod(None) is None


def test_the_frequency_and_symbol_rate_lead():
    assert placed("QPSK", 250e3, 1251e6, 1333333.3) == "1251.2500MHz:1.3333MBd:QPSK"
    assert placed("QPSK", -2500.0, 0.0, 9600) == "-2.5kHz:9.6kBd:QPSK"
    assert placed("QPSK", None, 0.0, 999999.9) == "1MBd:QPSK"
    assert placed(None, 250e3, 1251e6, 9600) is None


def test_a_signal_files_entry():
    s = {"id": 1, "offset": 25e3, "width": 25e3, "demod": {"profile": "ais/vhf"}}
    assert of_signal(s, 162e6) == "162.0250MHz:9.6kBd:GAUSS_0.4:2FSK:NRZI:hdlc"


@pytest.mark.parametrize("name, mapping, said", [
    ("qpsk", None, "QPSK"), ("qpsk", "R000 Grey Normal", "QPSK"), ("qpsk", "R090", "QPSK_R090"),
    ("qpsk", "R090 inverted", "QPSK_R090_CONJ"), ("qpsk", "R000 inverted", "QPSK_CONJ"),
    ("qpsk", [1, 3, 2, 0], "QPSK_R270"), ("bpsk", "R180", "BPSK_R180"), ("8psk", "dvb-s2", "8PSK"),
    ("8psk", "R045 DVB-S2 Normal", "8PSK_R045"), ("qpsk", "no such map", "QPSK"),
])
def test_a_modulations_map(name, mapping, said):
    from rpps.profile.describe import of_steps
    step = {"symbol": "constellation", "name": name, **({} if mapping is None else {"mapping": mapping})}
    assert of_steps([step]) == said
