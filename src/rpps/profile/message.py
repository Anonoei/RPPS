"""Decoded messages: what a profile receives, one record a frame, for a program to show or keep (rpps.profile)

A step that knows where a frame starts and whether it checked out (a link header, an LTE channel) emits it with
rp.base.control.emit; the runner places it in the stream it was given and keeps it until `runner.take_messages()`:

    rx = rp.profile.load("adsb/mode_s").rx()
    for block in src(65536):
        rx(block)
        for m in rx.take_messages():
            print(m.kind, m.crc_ok, m.fields, m.payload.hex() if m.payload else "")

rp.profile.Decoder does this, and brings the samples to the profile's rate first.
"""
import copy

import numpy as np


class Message:
    """One decoded frame

    profile: the profile's name; kind: the step that emitted it (its id: "frame", "pdu", "pbch", "pdsch"...)
    fields: what the step decoded of the frame (header fields, a MIB, a DCI...)
    payload: the payload as bytes, most significant bit first (the last byte padded with zeros), None without one;
        bits: its length in bits
    crc_ok: whether the frame's check passed (False: shown so, fields as far as they were decoded), None without a check
    sample: where the frame starts, in samples of the stream the runner was given (a Decoder: of the samples it was fed),
        counted from the start of that stream
    start: where the frame a branch read it from starts, in the same samples (a TDMA burst's first, of a message from a
        block in its middle), None without one
    time: seconds: the source's time of that sample when it has one (a radio's timestamp), else sample/Fs
    freq: the signal's center frequency [Hz] when known (the stream's cf, a Decoder's cf + offset), else None
    quality: the profile's measure of its symbols when it has one (`stream.est["quality"]`: Es/N0, EVM), else None
    check: the definition behind crc_ok ("crc16_x25", a header's "crc24_ble"), None when unknown or without a check
    frame: the whole frame as received, as bytes (header, payload, FCS), when the step has more of it than the payload;
        None: the payload is the frame. frame_bits: its length in bits
    parts: where each part of `frame` is, {"header" | "payload" | "fcs" | ...: (first bit, bits)}; {} when frame is None
    """
    __slots__ = ("profile", "kind", "fields", "payload", "bits", "crc_ok", "sample", "start", "time", "freq", "quality", "check",
                 "frame", "frame_bits", "parts")

    def __init__(self, profile, kind, fields=None, payload=None, bits=0, crc_ok=None, sample=0, time=None, freq=None,
                 quality=None, check=None, frame=None, frame_bits=0, parts=None, start=None):
        self.profile, self.kind, self.fields = profile, kind, dict(fields or {})
        self.payload, self.bits, self.crc_ok = payload, int(bits), crc_ok
        self.sample, self.time, self.freq, self.quality = int(sample), time, freq, quality
        self.check, self.frame, self.frame_bits, self.parts = check, frame, int(frame_bits), dict(parts or {})
        self.start = None if start is None else int(start)

    def whole(self):
        """(bytes, bits, parts) of the frame: `frame` when the step gave it, else the payload as the one part"""
        if self.frame is not None:
            return self.frame, self.frame_bits, self.parts
        return (self.payload or b""), self.bits, ({"payload": (0, self.bits)} if self.payload is not None else {})

    @staticmethod
    def payload_of(bits):
        """(bytes, number of bits) of a bit array (bool, 0/1, or soft values: negative is a one), MSB first"""
        if bits is None:
            return None, 0
        b = np.asarray(bits)
        if b.dtype.kind == "f":
            b = b < 0
        b = b.astype(bool).ravel()
        return np.packbits(b).tobytes(), len(b)

    def to_dict(self):
        """Plain values, for JSON"""
        q = self.quality
        if q is not None and not isinstance(q, dict):
            q = {k: getattr(q, k) for k in getattr(q, "__slots__", ()) if isinstance(getattr(q, k), (int, float))}
        where = {} if self.start is None else {"start": self.start}
        return {**where, "profile": self.profile, "kind": self.kind, "fields": {k: _plain(v) for k, v in self.fields.items()},
                "payload": None if self.payload is None else self.payload.hex(), "bits": self.bits,
                "crc_ok": self.crc_ok, "check": self.check, "sample": self.sample, "time": self.time, "freq": self.freq,
                "quality": q, "frame": None if self.frame is None else self.frame.hex(), "frame_bits": self.frame_bits,
                "parts": {k: list(v) for k, v in self.parts.items()}}

    @classmethod
    def from_dict(cls, d):
        """The message `to_dict` gave (a messages.jsonl line); keys left out take their defaults"""
        raw = lambda v: None if v is None else bytes.fromhex(v)
        return cls(d.get("profile", ""), d.get("kind", ""), d.get("fields"), raw(d.get("payload")), d.get("bits", 0),
                   d.get("crc_ok"), d.get("sample", 0), d.get("time"), d.get("freq"), d.get("quality"), d.get("check"),
                   raw(d.get("frame")), d.get("frame_bits", 0), {k: tuple(v) for k, v in (d.get("parts") or {}).items()},
                   d.get("start"))

    def copy(self):
        return copy.copy(self)

    def placed(self, sample, Fs, cf=None, t0=None, start=None):
        """A copy placed in an outer stream: at `sample` there (its frame from `start`), of rate Fs (time from its t0), cf
        for freq when unknown"""
        m = copy.copy(self)
        m.sample = int(round(sample))
        m.start = None if start is None else int(round(start))
        m.time = (t0 or 0.0) + m.sample/Fs
        if m.freq is None and cf:
            m.freq = cf
        return m

    def __repr__(self):
        ok = {True: "ok", False: "FAILED", None: "-"}[self.crc_ok] + (f" ({self.check})" if self.check else "")
        f = ", ".join(f"{k}={v}" for k, v in self.fields.items())
        return f"<Message {self.profile} {self.kind} @{self.sample} {ok}: {f}{f' + {self.bits} bits' if self.bits else ''}>"

def packets(messages):
    """Packets of decoded frames (Message, or as their to_dict gives them, a messages.jsonl line), each by the capture
    rules of the profile it names. One whose profile is not found here (a chain's, a saved run of other definitions) or
    whose rule does not apply to it goes out as exported PDU data"""
    from ..errors import RPPSError
    from ..link.capture import Captures
    from .profile import load
    rules, plain, out = {}, Captures(), []
    for m in messages:
        if not isinstance(m, Message):
            m = Message.from_dict(m)
        if m.profile not in rules:
            try:
                rules[m.profile] = load(m.profile).capture
            except (RPPSError, ValueError, KeyError, OSError):
                rules[m.profile] = plain
        try:
            packet = rules[m.profile].packet(m)
        except (RPPSError, ValueError, KeyError, IndexError):
            packet = plain.packet(m)
        if packet is not None:
            out.append(packet)
    return out

def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).hex()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v
