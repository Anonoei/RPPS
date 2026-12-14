"""Link transform: data bits <-> packets: framing (HDLC, byte stuffing) and integrity checks (CRC, composite, checksum), defined in
config/crc, config/frame and config/header/link; packet compression in config/compression. Decoding refuses channel bits: decode them first (or `rp.code.Uncoded()` for no FEC)

A link header decodes packets too: a header inside a frame's payload (`{"link": "frame"}` then `{"link": "header"}`, the
frame step's `frame` and `frame_bits` driving the header's `frame` and `length`) strips a frame's own header and reads it.

Packets that cross frames (`rpps.link.packets`, `{"link": "packets"}`): a stream of packets in fixed frames' data fields,
cut back out by a pointer (CCSDS first header pointer, DVB-S2 SYNCD) and each packet's length, per channel; or one
frame cut at the offsets its header lists (`cuts`), each piece checked.

Records behind checked delimiters (`rpps.link.delimited`, `{"link": "delimited"}`): an aggregate frame's records, each
after a short header with its length and check; a damaged one costs its record alone.

Messages split across frames (`rpps.link.reassemble`, `{"link": "reassemble"}`): fragments that each say where they
belong (first and last flags, segment number and count, an address word that starts one) joined back, per channel, with
a check over the whole message.

Text (`rpps.link.text`, `{"link": "text", "name": "ita2"}`): a character code of config/alphabet (fixed width with shifts,
constant-weight sets, variable-length prefix codes) reading bits as text, gathered into messages.

Compression (`rpps.link.compression`, `{"link": "compression", "name": "vj_ppp"}`): headers rebuilt from stored
contexts (`rpps.link.context`), payloads decompressed alone or with a history (`rpps.link.payload`; DEFLATE, LZS in
`rpps.link.lzs`); decoding decompresses, encoding compresses, and a packet that can't be rebuilt is dropped and counted.

Packets given a trailer, null packets deleted (`rpps.link.trailer`, an operator on bits: DVB-S2's ISSY and DNP; a profile
step for it would need a framer that counts in the packets' own units).

Encapsulations (`rpps.link.encapsulation`, config/encapsulation): PDUs in variable length packets that fill frames,
fragmented where they don't fit (`{"link": "encapsulation", "name": "gse"}`).

Captures (`rpps.link.capture`): a profile's messages as packets of a link type (config/linktype), for Wireshark and
interfaces (rpps.source.PcapSink, rpps.source.Tun), each rule with its inverse for transmitting.
"""
from .crc import crc
from .hdlc import hdlc
from . import check
from .checksum import checksum
from .bytestuff import bytestuff
from .encap import Encap, CRC, Frame
from .header import Header
from . import lzs
from .compression import Compression
from .context import HeaderCompression
from .payload import PayloadCompression
from .serial import ls, load, root
from .text import Alphabet, Text, alphabet
from . import capture
from .trailer import Trailer
from .encapsulation import Encapsulation, load_encapsulation
from .capture import LinkType, linktype, Capture, Captures, Packet
