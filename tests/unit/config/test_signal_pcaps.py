"""`--pcaps`: a pcapng in each signal's folder; folder names any file system takes"""
import rpps as rp
from rpps.cli import parser, streams
from rpps.profile.receive import folder_name


def test_folder_names_have_no_character_windows_refuses():
    name = folder_name(2, {"profile": "p25/channel", "offset": 1.4128e6}, 852e6)
    assert name == "2_+853.4128MHz_p25-channel"
    assert not set('<>:"/\\|?*') & set(folder_name(3, {"profile": 'a:b*c"d|e?f<g>h\\i', "offset": 0}, 1e9))

def test_pcaps_is_an_option_of_monitor_and_rx():
    assert parser().parse_args(["monitor", "x.cf32", "--out", "o", "--pcaps"]).pcaps is True
    assert parser().parse_args(["rx", "signals.json", "--out", "o", "--pcaps"]).pcaps is True
    assert parser().parse_args(["monitor", "x.cf32", "--out", "o"]).pcaps is False

def test_a_signal_without_a_folder_writes_nothing(tmp_path):
    each = streams.SignalPcaps(rp, "message")
    each.write([(1, ["packet"])], {1: {"folder": None}}, {1: "one"})
    assert each.sinks == {} and not list(tmp_path.iterdir())
    each.close()

def test_a_file_is_closed_when_its_receiver_ends_and_added_to_when_it_starts_again(tmp_path):
    packet = rp.link.capture.Packet(rp.link.capture.LinkType("user0", 147), b"\x01\x02", profile="p", kind="frame")
    status, names = {1: {"folder": str(tmp_path), "state": "locked"}}, {1: "one"}
    each = streams.SignalPcaps(rp, "wall")
    each.write([(1, [packet])], status, names)
    status[1]["state"] = "done"
    each.write([], status, names)
    assert each.sinks == {}
    first = (tmp_path/"packets.pcapng").stat().st_size
    status[1]["state"] = "starting"
    each.write([(1, [packet])], status, names)
    each.close()
    assert (tmp_path/"packets.pcapng").stat().st_size == 2*first # (a section like the first, after it)
