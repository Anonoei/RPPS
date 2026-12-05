"""Signal sources and sinks: files, radios and memory (on pysdrlib), sockets, SigMF recordings, WAV, channels in shared
memory (`ShmSink`; received with `Device("shm@...")`); and packets: pcapng for Wireshark, live or in a file (`PcapSink`,
read back with `Pcap`), and a Linux TUN/TAP interface both ways (`Tun`).

`Sink` writes a file or, for a name ending .sigmf, a SigMF recording that `SigMF` reads back. `Device` takes a driver
name, a target ("hackrf@SERIAL", "server/hackrf-0"), a `pysdrlib.Radio` or a device; `open_device` and `split_gain` are
how it reads what it is given, for tools that drive a device themselves (`rpps record`)"""
from .. import _config
from . import formats

from .source import Source, Blocks, File, Memory, Device, Sink, open_device, split_gain
from .wav import write_wav, WavSink, Wav
from .net import Socket
from .sigmf import SigMF
from .shm import ShmSink
from .pcap import PcapSink, Pcap
from .tun import Tun
from .transmit import DeviceSink
