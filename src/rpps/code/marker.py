"""A sync marker among channel bits: a known word before each block of `length` bits (CCSDS ASM before each frame)

    coded = frames * rp.code.Marker(0x1ACFFC1D, 32, length=8160)     # transmit: the word, then 8160 bits, again...
    frames = aligned / rp.code.Marker(0x1ACFFC1D, 32, length=8160)   # receive: the word stripped, mismatches counted

Attaching the marker is a code transform (known structure among channel bits); finding it in an unaligned stream is sync:
`rp.sync.Delimiter(word, bits, length=..., keep=True)` gives each frame from its word on, aligned, which this then strips.
In a profile {"sync": "find_word", "word": "0x1ACFFC1D", "bits": 32, "length": 8160} is both: the search with the word kept,
then this as the step {"code": "insert", "word": "0x1ACFFC1D", "bits": 32, "length": 8160}, which can also be written alone.
Without `length` the frames are whatever a profile's control delimits (`frame`, from a header on transmit, a delimiter on
receive): the word goes before each, and is stripped from the start of each (Mode S: a preamble before frames of 56 or 112
bits). Soft values pass through; the decoded data's `errors` holds the word's mismatched bits per frame stripped.

tail: transmitting, a word after each frame of no fixed length (the CLTU tail sequence: the receiver's code rejects it,
which ends the frame), sent before the next frame's word or at the stream's end. Receiving leaves it to that code.

restore: the word is known structure the channel does not carry (an MPEG sync byte a segment sync takes the place of), so
the sides turn round: receive puts the word before each `length` bits, transmit takes it off each frame of word + length
bits (and counts what differs in nothing). It needs `length`.
"""
import numpy as np

from ..base import Mod, Digital, dtype
from ..base.device import bits_of, BITS
from ..base.rpps import Pipe, align, failed_of, frame_pieces
from ..base.types import Category, Rep
from ..sequence.word import word_bits
from ..base.control import anchor
from ..base.device import gpu_only

class Marker(Pipe):
    CATEGORY = Category.CODE
    CONTROLS = {"frame": "live", "sequence": "live"} # A frame starts here (frames of no fixed length): the word goes before it,
    # or is stripped; sequence: another word (a word sequence definition) from here on, as a burst's type says
    _starts = 0 # Frame starts the controls gave (a stream's first frame starts with it); a stream's ctx keeps those it began

    def __init__(self, word, bits=None, length=None, order="msb", restore=False, tail=None, words=1):
        self.word = word_bits(word, bits, order)
        self.turns = None # Several words of one length, put before successive frames in turn (a frame counter)
        if int(words) > 1:
            if length is None or restore or len(self.word) % int(words):
                raise ValueError(f"Marker: {words} words in turn are of one length, before frames of a `length`, not restored")
            self.turns = self.word.reshape(int(words), -1)
            self.word = self.turns[0]
        self.tail = np.zeros(0, bool) if tail is None else np.asarray(tail, bool)
        if len(self.tail) and length is not None:
            raise ValueError("Marker: a tail follows frames of no fixed length (a profile's control starts them)")
        self.n = len(self.word)
        self.length = None if length is None else int(length)
        if self.length is not None and self.length <= 0:
            raise ValueError("Marker: the frame length in bits after the word is positive (or None: frames by control)")
        self.restore = bool(restore)
        if self.restore and self.length is None:
            raise ValueError("Marker: `restore` puts the word before each `length` bits: give the length")

    def __str__(self):
        return f"Marker({self.n}+{self.length if self.length else 'frame'})"

    def control(self, frame=None, sequence=None):
        if sequence is not None:
            from .. import sequence as seq
            w = seq.load(sequence)
            if not hasattr(w, "bits"):
                raise ValueError(f"Marker: {sequence!r} is not a word")
            self.word = np.asarray(w.bits, bool)
            self.n = len(self.word)
        self._starts += 1

    def _starting(self, ctx):
        """Whether a frame starts here that the stream has not begun (and now has)"""
        if ctx.get((self, "begun")) == self._starts:
            return False
        ctx[(self, "begun")] = self._starts
        return True

    def takes(self, encode):
        return {Rep.DATA, Rep.CHANNEL}

    def pos_rate(self, decode):
        if self.length is None:
            return 1.0 # Frames by control: one for one between the words, which are anchored
        L, n = self.length, self.n
        return L/(L + n) if decode != self.restore else (L + n)/L

    def encode(self, data):
        ctx = dict(data.ctx)
        x = np.asarray(data.bits()).astype(bool)
        if self.restore: # The frame without its word
            x = align(ctx, (self, "tx"), x, self.n + self.length, pad=True)
            y = x.reshape(-1, self.n + self.length)[:, self.n:].reshape(-1)
            return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.CHANNEL)
        if self.length is None: # One frame per call (from a frame start): the word, then the bits (none yet: the word waits);
            parts = []              # the tail of the frame before goes first, the last one's at the end
            if len(x) and self._starting(ctx):
                if ctx.pop((self, "open"), False):
                    parts.append(self.tail)
                anchor(data.meta, self, data.meta.pos, len(self.tail)*bool(parts) + self.n) # Its first bit follows the word
                parts.append(self.word)
                ctx[(self, "open")] = len(self.tail) > 0
            parts.append(x)
            if data.flush and ctx.pop((self, "open"), False):
                parts.append(self.tail)
            y = np.concatenate(parts) if len(parts) > 1 else x
            return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.CHANNEL)
        x = align(ctx, (self, "tx"), x, self.length, pad=True)
        frames = x.reshape(-1, self.length)
        if self.turns is None:
            words = np.broadcast_to(self.word, (len(frames), self.n))
        else:
            first = ctx.get((self, "turn"), 0)
            words = self.turns[(first + np.arange(len(frames))) % len(self.turns)]
            ctx[(self, "turn")] = (first + len(frames)) % len(self.turns)
        y = np.concatenate((words, frames), axis=1).reshape(-1)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.CHANNEL)

    def decode(self, data):
        ctx = dict(data.ctx)
        soft = isinstance(data, Mod) and data.is_soft
        x = np.asarray(data.data, dtype=np.float64) if soft else np.asarray(data.bits()).astype(bool)
        errors = None
        if self.restore: # The word goes back before each frame
            x = align(ctx, (self, "rx"), x, self.length, pad=False)
            frames = x.reshape(-1, self.length)
            word = np.where(self.word, -50.0, 50.0) if soft else self.word
            y = np.concatenate((np.broadcast_to(word, (len(frames), self.n)), frames), axis=1).reshape(-1)
            failed = failed_of(data)
            if failed is not None and len(failed) == len(frames)*self.length and failed.any():
                failed = np.repeat(failed.reshape(-1, self.length).any(axis=1), self.n + self.length)
            else:
                failed = None
        elif self.length is None: # The word at each frame start is stripped (held while it is not all in yet)
            key = (self, "strip")
            if self._starting(ctx):
                ctx[key] = np.zeros(0, dtype=x.dtype)
            held = ctx.pop(key, None)
            y = x
            if held is not None:
                head = np.concatenate((held, x))
                if len(head) < self.n and not ctx.get("flush"):
                    ctx[key] = head
                    y = x[:0]
                else:
                    w = head[:self.n]
                    hard = w < 0 if soft else w.astype(bool)
                    errors = np.array([int(np.count_nonzero(hard != self.word[:len(hard)]))])
                    y = head[self.n:]
                    anchor(data.meta, self, data.meta.pos + self.n - len(held), 0) # The first bit after the word
        else:
            held = ctx.get((self, "rx"))
            at = data.meta.pos - (0 if held is None else len(held)) # (where the first whole frame's word starts)
            x = align(ctx, (self, "rx"), x, self.n + self.length, pad=False)
            frames = x.reshape(-1, self.n + self.length)
            for j in range(len(frames)): # Each frame's word, and its first bit after it, are where its data starts
                a = at + j*(self.n + self.length)
                anchor(data.meta, self, a, j*self.length)
                anchor(data.meta, self, a + self.n, j*self.length, rate=1.0)
            head = frames[:, :self.n]
            hard = head < 0 if soft else head
            errors = np.count_nonzero(hard != self.word[None, :], axis=1)
            y = frames[:, self.n:].reshape(-1)
        if soft:
            out = data.derive(y.astype(dtype.LLR.dtype), self.CATEGORY, dtype.LLR, Mod, ctx, rep=Rep.DATA)
        else:
            out = data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA)
        out.errors = errors
        if self.restore:
            out.failed = failed
        return out

    def decode_frames(self, data, starts):
        """`decode` with a frame starting at each of `starts` (items): the word is stripped from each"""
        if self.length is not None or self.restore:
            return None
        ctx = dict(data.ctx)
        soft = isinstance(data, Mod) and data.is_soft
        x = np.asarray(data.data, dtype=np.float64) if soft else np.asarray(data.bits()).astype(bool)
        key, flush = (self, "strip"), ctx.get("flush")
        if self._starting(ctx):
            ctx[key] = np.zeros(0, dtype=x.dtype)
        parts, n_out, errors = [], 0, None
        pieces = frame_pieces(len(x), starts)
        for a, b, new in pieces:
            if new:
                ctx[key] = np.zeros(0, dtype=x.dtype)
            held = ctx.pop(key, None)
            y = x[a:b]
            if held is not None:
                head = np.concatenate((held, y))
                if len(head) < self.n and not (flush and b == len(x)):
                    ctx[key] = head
                    y = x[:0]
                else:
                    w = head[:self.n]
                    hard = w < 0 if soft else w.astype(bool)
                    errors = np.array([int(np.count_nonzero(hard != self.word[:len(hard)]))])
                    y = head[self.n:]
                    anchor(data.meta, self, data.meta.pos + a + self.n - len(held), n_out)
            parts.append(y)
            n_out += len(y)
        y = np.concatenate(parts) if parts else x
        if soft:
            out = data.derive(y.astype(dtype.LLR.dtype), self.CATEGORY, dtype.LLR, Mod, ctx, rep=Rep.DATA)
        else:
            out = data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA)
        out.errors = errors if len(pieces) == 1 else None
        return out

    @gpu_only
    def rows_form(self, i, rows, gpu):
        """rpps.base.rows, a GPU's: a marker of a fixed spacing taken off"""
        if i.kind != BITS or self.restore or self.length is None:
            return None
        return bits_of(gpu.gather_rows(rows, self.n + self.length, np.arange(self.n, self.n + self.length), incap=i.cap), i)
