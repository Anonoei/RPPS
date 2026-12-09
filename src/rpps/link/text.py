"""Character codes as definitions: bits to text and back

    {"link": "text", "name": "ita2"}                       in a profile; rp.link.Text("morse") as an operator
    text = bits / rp.link.Text("ita2")                     # the UTF-8 bytes of the text
    bits = rp.Data(b"CQ CQ") * rp.link.Text("ita2")

A definition, config/alphabet/<name>.json (`rp.link.alphabet("ita2")`). Codes are strings of 0 and 1 in the order
sent.

    {"type": "fixed", "bits": 5,                       every character `bits` long
     "codes": {"11000": ["A", "-"],                    code: its text, or one text per shift in the order of "shifts"
               "00000": ""},                           ("": a character that says nothing: blank, idle, phasing)
     "shifts": {"letters": "11111", "figures": "11011"},    codes that select a shift for the characters after them
     "start": "letters",                               the shift before the first shift code
     "fold": "upper"}                                  encoding: text taken as upper (or "lower") case
A code not in the table is an error (a constant-weight or other per-character check is the codes it lists: any other
word fails it).

    {"type": "prefix",                                 codes of different lengths
     "separator": 2,                                   so many zeros (or more) end a character (a varicode: no code has
                                                       that many in a row, each starts and ends with 1). 0: no
                                                       separator, the codes form a prefix-free set, read bit by bit
     "gap": {"zeros": 7, "min": 5, "text": " "},       a longer run of zeros is also text (a word space): decoded from
                                                       "min" zeros on, sent as "zeros"
     "codes": {"1": " ", "1011": "a"}}

Texts longer than one character (a prosign, "<SK>") are decoded, not encoded; the first code listing a text sends it.

**Decoding** (`Text`) gives the text's UTF-8 bytes as they are read. Text is also gathered into messages
(rpps.profile.message): one ends after the `end` string, at `max` characters, or at a flush; fields "text" and
"errors" (unknown codes, and characters a decoder before marked failed: shown as `error`), from where its first
character starts. With `unshift`, receiving that text puts the shift back to the first ("unshift on space"). A
separator code's character ends at its separator: one still open when the stream ends was cut (or is noise), not read.

**Encoding** sends the bytes' text: a fixed code's shift code where the shift changes (always before the first
character that has one shift only), a prefix code's characters each followed by its separator; `lead` and `tail` zero
bits before the first and after the last (a varicode's idle). A character the table lacks raises.
"""
import codecs

import numpy as np

from .. import _config
from ..base import Digital, dtype
from ..base.rpps import Pipe, failed_of
from ..base.types import Category, Rep
from ..base.control import emit, anchor
from ..errors import ConfigError

KEYS = {"fixed": ("bits", "codes", "shifts", "start", "fold"), "prefix": ("separator", "gap", "codes", "fold")}

def _bits(code, where):
    if not isinstance(code, str) or not code or set(code) - {"0", "1"}:
        raise ConfigError(f"{where}: a code is a string of 0 and 1, not {code!r}")
    return code

class Alphabet:
    """A character code (see module)"""
    def __init__(self, name, obj):
        self.name = name
        where = f"alphabet {name}"
        self.type = obj.get("type")
        if self.type not in KEYS:
            raise ConfigError(f"{where}: type is fixed or prefix, not {self.type!r}")
        codes = obj.get("codes")
        if not codes:
            raise ConfigError(f"{where}: needs \"codes\"")
        self.fold = obj.get("fold")
        if self.fold not in (None, "upper", "lower"):
            raise ConfigError(f"{where}: fold is upper or lower")
        self.shifts, self.shift_codes, self.width = [None], {}, None
        self.separator, self.gap = 0, None
        if self.type == "fixed":
            self.width = int(obj.get("bits", 0))
            shifts = obj.get("shifts") or {}
            if shifts:
                self.shifts = list(shifts)
                self.shift_codes = {_bits(c, where): i for i, (_, c) in enumerate(shifts.items())}
            start = obj.get("start", self.shifts[0])
            if start not in self.shifts:
                raise ConfigError(f"{where}: start is one of the shifts {self.shifts}")
            self.start = self.shifts.index(start)
        else:
            self.start = 0
            self.separator = int(obj.get("separator", 0))
            gap = obj.get("gap")
            if gap:
                if not self.separator or set(gap) - {"zeros", "min", "text"} or "zeros" not in gap:
                    raise ConfigError(f"{where}: gap is {{\"zeros\", \"min\", \"text\"}}, of a code with a separator")
                self.gap = (int(gap["zeros"]), int(gap.get("min", gap["zeros"])), gap.get("text", " "))
        n = len(self.shifts)
        self.codes, self.send = {}, {}
        for code, text in codes.items():
            _bits(code, where)
            texts = list(text) if isinstance(text, list) else [text]*n
            if len(texts) != n or not all(isinstance(t, str) for t in texts):
                raise ConfigError(f"{where}: {code}: a text, or one per shift ({n})")
            if self.width is not None and len(code) != self.width:
                raise ConfigError(f"{where}: {code} is not {self.width} bits")
            if code in self.shift_codes:
                raise ConfigError(f"{where}: {code} is a shift code")
            if self.separator and (code[0] == "0" or code[-1] == "0" or "0"*self.separator in code):
                raise ConfigError(f"{where}: {code}: with a separator a code starts and ends with 1 and holds no "
                                  f"{self.separator} zeros in a row")
            self.codes[code] = texts
            for i, t in enumerate(texts):
                if t:
                    self.send.setdefault(t, {}).setdefault(i, code)
        if self.type == "prefix" and not self.separator:
            ordered = sorted(self.codes)
            if any(b.startswith(a) for a, b in zip(ordered, ordered[1:])):
                raise ConfigError(f"{where}: without a separator no code may start another")
        self.longest = max(len(c) for c in self.codes)

    @staticmethod
    def load(name, obj):
        t = obj.get("type")
        return Alphabet(name, {k: obj[k] for k in ("type", *KEYS.get(t, ("codes",))) if k in obj})

# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_config.declare_definition("alphabet", {"bits": "int! bits a character", "codes": "dict! characters by code", "shifts": "dict shift characters",
    "fold": "str case characters are folded to", "start": "str the shift it starts in"}, "fixed")
_config.declare_definition("alphabet", {"codes": "dict! characters by code", "separator": "int|str the gap between them", "gap": "dict longer gaps",
    "fold": "str case folding"}, "prefix")

DOMAIN = _config.register_domain("alphabet", {"alphabet": Alphabet.load})

def alphabet(name):
    """The alphabet definition `name` (config/alphabet)"""
    return _config.load("alphabet", name)

class Text(Pipe):
    """Bits to text and back by an alphabet (see module)"""
    CATEGORY = Category.LINK
    EMITS = True

    def __init__(self, code, end="\n", max=1000, error="�", unshift=None, lead=0, tail=0, name="text"):
        self.alphabet = alphabet(code) if isinstance(code, str) else code
        self.end, self.max, self.error, self.unshift = end, int(max), error, unshift
        self.lead, self.tail, self.name = int(lead), int(tail), name
        if self.max < 1:
            raise ConfigError("text: max is 1 or more characters")

    def __str__(self):
        return f"Text({self.alphabet.name})"

    def takes(self, encode):
        return {Rep.DATA, Rep.PACKETS}

    def pos_rate(self, decode):
        return None # characters of varying length: measured

    # ---- receive

    def decode(self, data):
        a = self.alphabet
        ctx = dict(data.ctx)
        key = (self, "rx")
        old = ctx.get(key)
        st = dict(old) if old is not None else {"held": "", "bad": [], "pos": data.meta.pos, "shift": a.start,
                                                 "msg": [], "at": 0, "errors": 0, "zeros": 0, "some": False,
                                                 "skip": False}
        st["msg"] = list(st["msg"])
        ctx[key] = st
        x = np.asarray(data.bits()).astype(bool).reshape(-1)
        failed = failed_of(data)
        failed = np.zeros(len(x), bool) if failed is None else np.asarray(failed, bool)
        if not st["held"]:
            st["pos"] = data.meta.pos
        s = st["held"] + "".join("1" if b else "0" for b in x)
        bad = st["bad"] + list(np.flatnonzero(failed) + len(st["held"]))
        base = st["pos"]
        est = data.meta.stream.est.setdefault(self.name, {"characters": 0, "errors": 0, "messages": 0})
        est = data.meta.stream.est[self.name] = dict(est)
        out, n_out = [], 0

        def finish():
            text = "".join(st["msg"])
            if text:
                raw = text.encode("utf-8", "replace")
                emit(data.meta, self, None, {"text": text, "errors": st["errors"]},
                     np.unpackbits(np.frombuffer(raw, np.uint8)).astype(bool), None, st["at"])
                est["messages"] += 1
            st["msg"], st["errors"] = [], 0

        def say(text, at, error=False):
            nonlocal n_out
            if not st["msg"]:
                st["at"] = base + at
                anchor(data.meta, self, base + at, n_out)
            st["msg"].append(text)
            st["errors"] += error
            est["characters"] += 1
            est["errors"] += error
            out.append(text)
            n_out += 8*len(text.encode("utf-8", "replace"))
            if self.unshift is not None and text == self.unshift:
                st["shift"] = a.start
            if len(st["msg"]) >= self.max or (self.end and "".join(st["msg"][-len(self.end):]).endswith(self.end)):
                finish()

        def character(code, at):
            is_bad = any(at <= b < at + len(code) for b in bad)
            if not is_bad and code in a.shift_codes:
                st["shift"] = a.shift_codes[code]
                return
            texts = None if is_bad else a.codes.get(code)
            if texts is None:
                say(self.error, at, True)
            elif texts[st["shift"]]:
                say(texts[st["shift"]], at)

        i = 0
        if a.width is not None:
            w = a.width
            while i + w <= len(s):
                character(s[i:i + w], i)
                i += w
        elif a.separator:
            sep = "0"*a.separator
            while True:
                if st["skip"]: # (a character too long to be one: on to the next separator)
                    end = s.find(sep, i)
                    if end < 0:
                        i = max(i, len(s) - a.separator + 1)
                        break
                    i, st["skip"] = end, False
                one = s.find("1", i)
                if one < 0:
                    st["zeros"] += len(s) - i
                    i = len(s)
                    break
                st["zeros"] += one - i
                i = one
                end = s.find(sep, one)
                if end < 0:
                    if data.flush: # (a character ends at its separator: one the stream ends in was cut, or is noise)
                        st["zeros"] += len(s) - one
                        i = len(s)
                        break
                    if len(s) - one > 4*a.longest: # no separator in sight: not this code
                        say(self.error, one, True)
                        st["zeros"], st["some"], st["skip"] = 0, True, True
                        continue
                    else:
                        break
                if a.gap and st["some"] and st["zeros"] >= a.gap[1]:
                    say(a.gap[2], one)
                character(s[one:end], one)
                st["zeros"], st["some"] = 0, True
                i = end
        else:
            while i < len(s):
                n = next((n for n in range(1, a.longest + 1) if s[i:i + n] in a.codes and i + n <= len(s)), None)
                if n is None:
                    if len(s) - i < a.longest:
                        break
                    say(self.error, i, True)
                    i += 1
                    continue
                character(s[i:i + n], i)
                i += n
        st["held"], st["pos"] = s[i:], base + i
        st["bad"] = [b - i for b in bad if b >= i]
        if data.flush:
            finish()
            del ctx[key]
        raw = "".join(out).encode("utf-8", "replace")
        y = np.unpackbits(np.frombuffer(raw, np.uint8)).astype(bool) if raw else np.zeros(0, bool)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.PACKETS)

    # ---- transmit

    def encode(self, data):
        a = self.alphabet
        ctx = dict(data.ctx)
        key = (self, "tx")
        old = ctx.get(key)
        st = dict(old) if old is not None else {"shift": None, "held": b"", "started": False, "zeros": 0}
        ctx[key] = st
        x = np.asarray(data.bits()).astype(np.uint8).reshape(-1)
        raw = st["held"] + np.packbits(x).tobytes()
        decoder = codecs.getincrementaldecoder("utf-8")()
        text = decoder.decode(raw, final=bool(data.flush))
        st["held"] = decoder.getstate()[0]
        if a.fold:
            text = getattr(text, a.fold)()
        out = []
        if not st["started"]:
            st["started"] = True
            out.append("0"*self.lead)
        for c in text:
            if a.gap and c == a.gap[2]:
                out.append("0"*max(a.gap[0] - st["zeros"], 0))
                st["zeros"] = a.gap[0]
                continue
            by_shift = a.send.get(c)
            if by_shift is None:
                raise ValueError(f"text {a.name}: no code for {c!r}")
            if len(a.shifts) > 1:
                every = len(by_shift) == len(a.shifts) and len(set(by_shift.values())) == 1
                if not every and st["shift"] not in by_shift:
                    shift = min(by_shift)
                    out.append(next(code for code, i in a.shift_codes.items() if i == shift))
                    st["shift"] = shift
                code = by_shift[st["shift"]] if st["shift"] in by_shift else by_shift[min(by_shift)]
                if self.unshift is not None and c == self.unshift:
                    st["shift"] = a.start
            else:
                code = by_shift[0]
            out.append(code + "0"*a.separator)
            st["zeros"] = a.separator
        if data.flush:
            out.append("0"*self.tail)
            del ctx[key]
        s = "".join(out)
        y = np.frombuffer(s.encode(), np.uint8) == ord("1") if s else np.zeros(0, bool)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA)
