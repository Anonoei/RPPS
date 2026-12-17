"""rp.source.Pcap on captures cut short or damaged"""
import io
import struct

import pytest

from rpps.source.pcap import Pcap, PcapSink


def _pcapng():
    buf = io.BytesIO()
    s = PcapSink(buf)
    for i in range(3):
        s.raw("t", 1, bytes(range(30)), 1.5 + i, "c")
    return buf.getvalue()

def _pcap():
    head = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    return head + (struct.pack("<IIII", 1, 2, 30, 30) + bytes(range(30)))*3

@pytest.mark.parametrize("make", [_pcapng, _pcap])
def test_a_capture_cut_anywhere_ends_at_its_last_whole_packet(make):
    d = make()
    for n in range(len(d) + 1):
        try:
            got = [r.data for r in Pcap(d[:n])]
        except ValueError: # (not four bytes of a magic number)
            assert n < 4
            continue
        assert got == [bytes(range(30))]*len(got) and len(got) <= 3
    assert len(got) == 3

@pytest.mark.parametrize("make", [_pcapng, _pcap])
def test_a_damaged_capture_reads_or_says_it_is_damaged(make):
    d = make()
    for at in range(len(d) - 3):
        for word in (b"\0\0\0\0", b"\xff\xff\xff\xff", b"\x01\0\0\0"):
            try:
                list(Pcap(d[:at] + word + d[at + 4:]))
            except ValueError as e:
                assert str(e).startswith("Pcap: ")

def test_a_packet_of_no_interface_is_damage():
    d = bytearray(_pcapng())
    at = d.index(struct.pack("<I", 6)) # (the first packet block: its interface follows type and length)
    d[at + 8:at + 12] = struct.pack("<I", 7)
    with pytest.raises(ValueError, match="interface 7"):
        list(Pcap(bytes(d)))
