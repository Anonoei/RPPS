"""Answering what is received: rules that turn a decoded Message into a frame to send

    dec = rp.profile.Decoder("zwave/r2", Fs=src.Fs)
    answer = rp.profile.Responder(rp.profile.Encoder("zwave/r2", rate=40e3), "ack.json")
    for block in src(4096):
        for m in dec.feed(block):
            if (out := answer(m)) is not None:
                out >> radio                                                    # (rpps reply)

The rules are a JSON object (a file, or a dict), the first that matches a message answering it:

    {"state": {"n": 0},
     "rules": [{"name": "ack", "when": "ack_req and dst == 5",
                "set": {"n": "n + 1"},
                "send": {"fields": {"header_type": 3, "dst": "src", "src": "dst", "seq": "seq"}, "payload": ""}}]}

- when: an expression over the message's header fields, the state, `payload` (hex), `payload_bytes` and `kind`; none:
  every message. kind: only that kind's.
- when and the other expressions may also name `time`, the seconds at which the message's frame was received.
- set: state variables worked out (before `send`), so an exchange of several steps is a state that moves.
- send: fields: header fields of the reply, a number as it is, a string an expression; payload: hex, "echo" (the one
  received) or {"expr": "..."} giving hex; bits: how many bits of it are sent (cut or filled with zeros), for a payload
  that is not whole bytes. spoil: send a wrong check. A rule without `send` only moves the state.
- send's profile: the reply is another profile's frame than the Encoder's (a mobile hears the downlink and answers on
  the uplink), with its `params` and its data `rate`; fields of a profile that ends in branches are {step: {field: value}}.
- send's at: seconds after the message's `time` at which the reply's first sample belongs (a slot of a TDMA uplink); the
  absolute time is the Responder's `at` after the call, for a timed transmit (None: as soon as it is made).
- failed: true lets a rule answer frames whose check failed (others never do).
In Python a rule may also be a function `rule(message, state)` giving (payload bytes, {field: value}) or None: what
needs a cipher, a counter kept elsewhere, another program.

A radio that hears itself would answer its own frames: one like a frame just sent is left alone for
settings.reply.ECHO_S, and no more than settings.reply.RATE replies are sent a second. The reply goes out as soon as it
is made (or at `--delay` after the frame began, timed transmit), after the receiver has the whole frame: a burst profile has it once its `burst` step's
`gap_s` of quiet follows. Use it on equipment you own or may test, in a band you may use.
"""
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from .. import _config
from .._sentinel import SENTINEL
from ..errors import ConfigError
from . import settings

RULE_KEYS = ("name", "kind", "when", "set", "send", "failed")
SEND_KEYS = ("fields", "payload", "bits", "spoil", "profile", "params", "rate", "at")

class Responder:
    """Messages in, reply samples out (see module)

    encoder: an rp.profile.Encoder (the replies' profile and data rate); rules: a dict or a JSON file as in the module,
    or a list of rules (dicts and functions); state: the state's first values, over the rules' own; limit: replies sent
    at most, then none (None: no end). clock: seconds, for the rate and echo guards. encoder may be None when every rule
    that sends names its profile.
    at: when the last reply belongs, in the messages' time (None: now); sent: replies made; state: as it is now; last: (rule name, payload, fields) of the last reply"""
    def __init__(self, encoder, rules, state=None, limit=None, clock=time.monotonic):
        if isinstance(rules, (str, Path)):
            try:
                rules = json.loads(Path(rules).read_text())
            except json.JSONDecodeError as e:
                raise ConfigError(f"reply rules {rules}: not JSON: {e}") from None
        if isinstance(rules, dict):
            if set(rules) - {"state", "rules", "comment"} or "rules" not in rules:
                raise ConfigError(f"reply rules are {{\"state\": {{...}}, \"rules\": [...]}}, not keys {sorted(rules)}")
            state = {**rules.get("state", {}), **(state or {})}
            rules = rules["rules"]
        for i, r in enumerate(rules):
            if callable(r):
                continue
            if bad := set(r) - set(RULE_KEYS) - {"comment"}:
                raise ConfigError(f"reply rule {i}: unknown keys {sorted(bad)} ({', '.join(RULE_KEYS)})")
            if bad := set(r.get("send") or {}) - set(SEND_KEYS):
                raise ConfigError(f"reply rule {i}: unknown send keys {sorted(bad)} ({', '.join(SEND_KEYS)})")
        self.encoder, self.rules, self.state = encoder, list(rules), dict(state or {})
        self.limit, self.clock = limit, clock
        self.sent, self.last, self.at = 0, None, None
        self._encoders = {}
        self._heard = deque() # (when, payload, fields) of the replies still guarded against

    def __call__(self, message):
        """The reply's samples (rp.Data), or None: no rule matched, or a guard held it back"""
        now = self.clock()
        while self._heard and now - self._heard[0][0] > max(settings.reply.ECHO_S, 1.0):
            self._heard.popleft()
        if self._own(message, now) or (self.limit is not None and self.sent >= self.limit):
            return None
        for i, rule in enumerate(self.rules):
            got = self._match(rule, message, i)
            if got is None:
                continue
            name, payload, fields, spoil, send = got
            if payload is None or sum(now - t <= 1.0 for t, _, _ in self._heard) >= settings.reply.RATE:
                return None
            out = self._send(rule, message, i, payload, fields, spoil, send)
            self._heard.append((now, payload, fields))
            self.sent, self.last = self.sent + 1, (name, payload, fields)
            return out
        return None

    def _send(self, rule, m, i, payload, fields, spoil, send):
        """The reply's samples; sets `at`"""
        where = f"reply rule {name}" if (name := "" if callable(rule) else rule.get("name", str(i))) else "reply rule"
        names = self._names(m)
        self.at = None
        if "at" in send:
            if m.time is None:
                raise ConfigError(f"{where}: \"at\" counts from the message's time, and this message has none")
            self.at = m.time + float(_config.evaluate(str(send["at"]), names, where))
        enc = self.encoder
        if "profile" in send:
            params = {k: _config.evaluate(v, names, where) if isinstance(v, str) else v for k, v in (send.get("params") or {}).items()}
            key = (send["profile"], tuple(sorted(params.items())))
            if key not in self._encoders:
                from .encoder import Encoder
                self._encoders[key] = Encoder(send["profile"], send.get("rate", SENTINEL if enc is None else enc.rate), **params)
            enc = self._encoders[key]
        if enc is None:
            raise ConfigError(f"{where}: no profile to send with: give the Responder an Encoder, or the rule a \"profile\"")
        data = payload
        if "bits" in send:
            n = int(_config.evaluate(str(send["bits"]), names, where))
            data = np.zeros(n, bool)
            have = np.unpackbits(np.frombuffer(payload, np.uint8))[:n]
            data[:len(have)] = have
        if enc.nested():
            if spoil:
                raise ConfigError(f"{where}: {enc.profile.name} ends in branches: its check can't be spoiled")
            return enc.single(data, fields=fields or None)
        return enc.single(data, override=fields or None, spoil=spoil)

    def _names(self, m):
        body = m.payload or b""
        return {**m.fields, **self.state, "payload": body.hex(), "payload_bytes": len(body), "kind": m.kind, "time": m.time}

    def _own(self, m, now):
        return any(now - t <= settings.reply.ECHO_S and (m.payload or b"") == p
                   and all(m.fields.get(k) == v for k, v in f.items()) for t, p, f in self._heard)

    def _match(self, rule, m, i):
        """None: not this rule's message; else (name, payload or None to send nothing, fields, spoil)"""
        if callable(rule):
            if m.crc_ok is False:
                return None
            got = rule(m, self.state)
            return None if got is None else (getattr(rule, "__name__", str(i)), bytes(got[0]), dict(got[1] or {}), False, {})
        if (m.crc_ok is False and not rule.get("failed")) or rule.get("kind", m.kind) != m.kind:
            return None
        name = rule.get("name", str(i))
        where = f"reply rule {name}"
        body = m.payload or b""
        names = lambda: self._names(m)
        if "when" in rule:
            try:
                if not _config.evaluate(rule["when"], names(), where):
                    return None
            except ConfigError:
                if _used(rule["when"]) - set(names()): # (a message without a field the rule asks about is not its message)
                    return None
                raise
        new = {k: _config.evaluate(e, names(), where) for k, e in (rule.get("set") or {}).items()}
        self.state.update(new)
        send = rule.get("send")
        if send is None:
            return name, None, {}, False, {}
        def worked(v):
            if isinstance(v, dict):
                return {k: worked(x) for k, x in v.items()}
            return _config.evaluate(v, names(), where) if isinstance(v, str) else v
        fields = worked(send.get("fields") or {})
        p = send.get("payload", "")
        if p == "echo":
            payload = body
        else:
            if isinstance(p, dict):
                p = _config.evaluate(p["expr"], names(), where)
            try:
                payload = bytes.fromhex(p)
            except (ValueError, TypeError):
                raise ConfigError(f"{where}: a payload is hex, \"echo\" or {{\"expr\": ...}}, not {p!r}") from None
        return name, payload, fields, bool(send.get("spoil")), send

def _used(expr):
    """The names an expression reads"""
    import ast
    return {n.id for n in ast.walk(ast.parse(str(expr), mode="eval")) if isinstance(n, ast.Name)}
