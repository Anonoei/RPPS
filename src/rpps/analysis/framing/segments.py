"""Whether packets are fragments of IP packets, and which header bit says where one ends

    fit = rp.analysis.framing.segments.search(packets)   # packets: bytes, in the order they were sent
    print(fit)      # "2 header bytes, the last fragment has bit 0 set: 41 of 43 messages are IPv4 packets (38 from several)"

For each header length and each bit of the header, both ways round, the packets are joined up to each one the bit marks
as last, their headers taken off, and the joins are scored by what is an IPv4 packet whose total length and header
checksum hold. Only joins of several packets are evidence: whole packets behind a header are IP with no fragmenting.
The header found is what a `{"link": "reassemble"}` step then reads (rpps.link.reassemble).
"""
from .. import settings
from .compression import _ipv4


class SegmentFit:
    """header (bytes before each fragment's data), bit (of the header, 0 first and most significant), last (the bit's
    value on a message's last fragment), messages (joined), valid (of them, IPv4 packets), joined (valid from several)"""
    __slots__ = ("header", "bit", "last", "messages", "valid", "joined")

    def __init__(self, header, bit, last, messages, valid, joined):
        self.header, self.bit, self.last, self.messages, self.valid, self.joined = header, bit, last, messages, valid, joined

    def __str__(self):
        return (f"{self.header} header byte{'s'*(self.header > 1)}, the last fragment has bit {self.bit} {'set' if self.last else 'clear'}: "
                f"{self.valid} of {self.messages} messages are IPv4 packets ({self.joined} from several)")

    __repr__ = __str__


def search(packets, max_header=None):
    """The SegmentFit that joins `packets` into the most IPv4 packets, or None. max_header: most header bytes tried"""
    packets = [bytes(p) for p in packets]
    s = settings.segments
    best = None
    for header in range(1, (s.MAX_HEADER if max_header is None else max_header) + 1):
        usable = [p for p in packets if len(p) > header]
        if len(usable) < s.MIN_JOINED:
            break
        for bit in range(8*header):
            flags = [p[bit//8] >> (7 - bit % 8) & 1 for p in usable]
            for last in (1, 0):
                messages = valid = joined = 0
                parts = []
                for p, f in zip(usable, flags):
                    parts.append(p[header:])
                    if f == last:
                        messages += 1
                        if _ipv4(b"".join(parts)):
                            valid += 1
                            joined += len(parts) > 1
                        parts = []
                if joined >= s.MIN_JOINED and valid >= s.SHARE*messages and (best is None or (valid, joined) > (best.valid, best.joined)):
                    best = SegmentFit(header, bit, last, messages, valid, joined)
    return best
