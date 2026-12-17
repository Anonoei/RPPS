"""Signal sources and sinks: files, radios and memory (on pysdrlib), SigMF recordings, WAV, channels in shared
memory (`ShmSink`; received with `Device("shm@...")`); and packets: pcapng for Wireshark, live or in a file (`PcapSink`,
read back with `Pcap`; `rpps extcap` makes it an interface of Wireshark's own, and `PcapSink.raw` writes the spectrum it
records), and a Linux TUN/TAP interface both ways (`Tun`).

`Sink` writes a file or, for a name ending .sigmf, a SigMF recording that `SigMF` reads back. `Device` takes a driver
name, a target ("hackrf@SERIAL", "server/hackrf-0"), a raw I/Q stream ("tcpiq://host:port", "udpiq://:5004": the network's
samples, `sample_format=` their layout), a `pysdrlib.Radio` or a device. `Latest` reads a source in the background and
gives its newest samples to what looks at them as often as it can."""
from .. import _config
from . import formats
from .bits import read_bits
from .latest import Latest
from .pcap import Pcap, PcapSink
from .shm import ShmSink
from .sigmf import SigMF
from .source import Blocks, Device, File, Memory, Sink, Source
from .transmit import DeviceSink
from .tun import Tun
from .wav import Wav, WavSink, write_wav
