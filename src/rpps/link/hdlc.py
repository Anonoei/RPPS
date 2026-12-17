import numpy as np

from .. import _strings
from ..code.types.code_type import CodeType
from ..math import bits as bitops
from ._flagged import FlaggedStream

_s = _strings.of(__name__)

_REVERSED = bytes(bitops.reflect(i, 8) for i in range(256)) # Each byte with its bits reversed

class hdlc(CodeType, FlaggedStream):
    """HDLC framing: flags, bit stuffing and an FCS, defined by config (see config/frame)

    fcs: a `crc` instance. flag: the flag byte (0x7E). stuff: ones before a zero is inserted (5)
    nrzi: line coding (a 0 is a transition, a 1 is no change). order: how each byte (flag, payload, FCS) is sent, "lsb"
    (least significant bit first, the HDLC standard's) or "msb". The FCS is its `crc`'s over the bytes either way. Frames
    are whole bytes: one that isn't counts as an abort.
    min_bytes: shortest frame (including the FCS) accepted.
    training: bits sent before a transmission's flags, as they are (a modem's run-in: AIS's and VDL Mode 4's 0101...),
    through the line coding with the rest. idle: flags either side of a transmission's frames, besides their own.

    encode(frames, lead=0) takes a list of bytes (lead: more flags before them). A continuous transmitter sends `bare(frames)` between
    `flags(n)`, after `start(lead)` and before `end()`, with line coding after (a step of its own). decode(bits) returns the frames whose FCS checks out (status=True: also 0 or -1
    per frame found, by its FCS); deframe(bits) gives every frame with its FCS verdict, and the aborts.
    """
    def __init__(self, log, fcs, flag=0x7E, stuff=5, nrzi=False, min_bytes=4, order="lsb", training="", idle=2):
        super().__init__(log, None, 1, 1)
        if order not in ("lsb", "msb"):
            raise ValueError(_s.one_of(what="HDLC: order", choices=('msb', 'lsb'), got=order))
        self.fcs, self.flag, self.stuff, self.nrzi, self.min_bytes, self.order = fcs, flag, stuff, nrzi, min_bytes, order
        self.flag_bits = self._bits(bytes([flag]))
        if set(str(training)) - {"0", "1"}:
            raise ValueError(_s.hdlc_training_is_a_string_of(training=training))
        self.training, self.idle = np.array([c == "1" for c in str(training)], np.uint8), int(idle)

    def _bits(self, data):
        """Bytes as bits in the order they are sent"""
        return np.unpackbits(np.frombuffer(bytes(data), np.uint8), bitorder="little" if self.order == "lsb" else "big")

    def _stuffed(self, bits):
        out, ones = [], 0
        for b in bits:
            out.append(b)
            ones = ones + 1 if b else 0
            if ones == self.stuff:
                out.append(0)
                ones = 0
        return np.array(out, dtype=np.uint8)

    def frame(self, payload):
        """Bits of one frame: flag, stuffed payload + FCS, flag"""
        body = bytes(payload)
        body += self.fcs.to_bytes(self.fcs.compute(body))
        return np.concatenate((self.flag_bits, self._stuffed(self._bits(body)), self.flag_bits))

    def flags(self, n):
        """n flags as sent (no line coding): what a transmitter sends with no frame to send"""
        return np.tile(self.flag_bits, int(n)).astype(bool)

    def bare(self, frames):
        """The bits of the frames, each flag, stuffed payload with FCS, flag, as they follow one another (no training, no
        idle flags around them, no line coding): a continuous transmitter's frames (see `start`, `end`, `flags`)"""
        return np.concatenate([np.zeros(0, np.uint8)] + [self.frame(f) for f in frames]).astype(bool)

    def start(self, lead=0):
        """What a transmission begins with: the training, then the `idle` flags and `lead` more (as `encode` sends them)"""
        return np.concatenate((self.training, self.flags(self.idle + lead))).astype(bool)

    def end(self):
        """What a transmission ends with: the `idle` flags"""
        return self.flags(self.idle)

    def encode(self, frames, idle=None, lead=0, state=None):
        """Bits of the frames: the training, `idle` flags either side (None: the definition's) and `lead` more before (a
        transmitter's TXDELAY). state: a dict that holds the line level (NRZI) between calls: given, a stream cut into calls
        is the line coding of the stream, not of each call restarted"""
        idle = self.idle if idle is None else idle
        bits = np.concatenate([self.training, np.tile(self.flag_bits, idle + lead)] + [self.frame(f) for f in frames] + [np.tile(self.flag_bits, idle)])
        if self.nrzi:
            level = 0 if state is None else int(state.get("level", 0))
            bits = (np.cumsum(1 - bits) + level) % 2 # 0: toggle
            if state is not None and len(bits):
                state["level"] = int(bits[-1])
        return bits.astype(bool)

    def deframe(self, bits):
        """Frames as (payload bytes, fcs ok) in the bit stream, and the number of aborted frames"""
        frames, aborts = self.frames_at(bits)
        return [(p, ok) for _, p, ok, _ in frames], aborts

    def frames_at(self, bits):
        """Frames as (index of the opening flag in `bits`, payload bytes, fcs ok, the FCS bytes received), and the number of
        aborted frames"""
        b = np.asarray(bits, dtype=np.uint8)
        if self.nrzi:
            b = np.concatenate(([0], (b[1:] == b[:-1]).astype(np.uint8)))
        # Flags: the flag byte's bits as sent
        n = len(self.flag_bits)
        starts = bitops.find(b, self.flag_bits)
        spans = [(int(s), int(e)) for s, e in zip(starts[:-1], starts[1:]) if e - s > n] # (adjacent flags: idle)
        status, raws = bitops.unstuff(b, [s + n for s, _ in spans], [e for _, e in spans], self.stuff)
        if self.order == "msb": # (unstuff packs least significant bit first)
            raws = [r.translate(_REVERSED) for r in raws]
        frames, aborts = [], 0
        n_fcs = self.fcs.width // 8
        for (s, _), st, raw in zip(spans, status, raws):
            if st: # more than `stuff` ones inside, or not whole bytes
                aborts += 1
                continue
            if len(raw) < self.min_bytes:
                continue
            ok = self.fcs.to_bytes(self.fcs.compute(raw[:-n_fcs])) == raw[-n_fcs:]
            frames.append((s, raw[:-n_fcs], ok, raw[-n_fcs:]))
        return frames, aborts

    def _decode(self, bits):
        frames, _ = self.deframe(bits)
        good = [p for p, ok in frames if ok]
        out = np.concatenate([np.unpackbits(np.frombuffer(p, np.uint8)) for p in good]).astype(bool) if good else np.zeros(0, bool)
        return out, np.array([0 if ok else -1 for _, ok in frames], dtype=int)

    MAX_FRAME_BITS = 1 << 16 # Bits after a flag before the wait for a closing flag is given up

    def consumed(self, bits):
        """How many of these bits are done with: up to the last flag (a frame may be open there), or all but a flag's
        worth when nothing can start one. The rest waits for the next block, so a frame cut by a block boundary is whole"""
        b = np.asarray(bits, dtype=np.uint8)
        if self.nrzi:
            b = np.concatenate(([0], (b[1:] == b[:-1]).astype(np.uint8)))
        n = len(self.flag_bits)
        if len(b) < n:
            return 0
        starts = bitops.find(b, self.flag_bits)
        if not len(starts):
            return max(0, len(b) - (n - 1) - (1 if self.nrzi else 0))
        last = int(starts[-1])
        if len(b) - last > self.MAX_FRAME_BITS:
            return max(0, len(b) - (n - 1) - (1 if self.nrzi else 0))
        return max(0, last - (1 if self.nrzi else 0)) # (NRZI: the bit before the flag is its reference)

    @property
    def closing(self):
        return len(self.flag_bits) + (1 if self.nrzi else 0) # (the flag, and NRZI's reference bit before it)
