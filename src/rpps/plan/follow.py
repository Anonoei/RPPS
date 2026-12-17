"""Plans that follow another link's messages: each message of a downlink's says who may use a slot of the uplink

A builder definition (config/plan/builder/<family>/<name>.json) with "follow" in place of tables:

    "follow": {"kind": "aach",                 the messages followed, one a downlink slot (or a list of kinds that are)
               "slot": 0.0141667, "slots": 4,  seconds a slot, slots a frame
               "delay": 2,                     slots from a downlink slot to the uplink slot it speaks for
               "at": -0.001,                   seconds from a message's sample to its slot's start
               "frame": true,                  "at" counts from where the frame the message was read from starts
                                               (Message.start), the same for every kind a slot carries
               "symbol_rate": 18000, "bw": 25000,
               "when": [{"if": "header == 3 and field2 > 3",     the first that holds for a message's fields gives the
                         "owner": "field2",                      uplink slot: its assignment and the burst's fields;
                         "fields": {"access": "traffic"}}]}      none: nobody may send there

    b = rp.plan.builder("tetra/uplink")
    for m in downlink.take_messages():
        b.feed(m, Fs)                  # Fs: the downlink capture's sample rate
    bursts = rp.sync.Bursts(plan=b.plan, origin=0, gate="plan", ...)   # on an uplink capture that started with it

Where the transmissions themselves say which slots their senders will use next (a self-organising TDMA: AIS), the
definition has "reserve" in place of "when", and follows the same channel it plans. Every rule that holds for a message
reserves slots, counted from the message's own:

    "reserve": [{"if": "type == 3 and incr > 0",   (the message's fields, those of its "payload" by name)
                 "owner": "mmsi",                  whose slots they are
                 "after": "incr",                  slots from the message's slot to the first reserved
                 "times": "3", "every": "slots",   how many times, and slots from one to the next (once; a frame)
                 "length": "2",                    consecutive slots each time (1)
                 "fields": {"by": "itdma"}}]       the reserved bursts' fields

Rules that go by a frame number the followed messages do not carry themselves take it from those that do ("count"):

    "count": {"kind": "sch",                       the messages that say it, and the number one says, over its fields
              "value": "51*((t3 - t2) % 26) + t3",
              "every": 0.004615, "mod": 2715648,   seconds it takes to count one on, and where it wraps
              "as": "fn",                          the name every message's fields have it by
              "else": -1}                          what it is until one is heard (left out: the messages wait for one)

The slot grid is fitted to all the messages' times, so messages that were missed leave their slots unassigned and nothing
else. Times are the downlink capture's: an uplink capture that did not start with it gives its own origin.
"""
import numpy as np

from .. import _config
from ..errors import ConfigError
from . import Plan

_KEYS = {"kind", "slot", "slots", "delay", "at", "frame", "symbol_rate", "bw", "when", "reserve", "count", "comment"}
_COUNT = {"kind", "value", "every", "mod", "as", "else", "comment"}
_RULE = {"if", "owner", "after", "times", "every", "length", "fields", "comment"}


class Follower:
    """A plan from another link's messages (see the module). `plan` is None until a message is in"""
    def __init__(self, name, obj):
        self.name, self.ticks = name, float(obj.get("clock", 27e6))
        f = obj["follow"]
        where = f"plan builder {name}: follow"
        if bad := sorted(set(f) - _KEYS):
            raise ConfigError(f"{where} takes {', '.join(sorted(_KEYS))}, not {', '.join(bad)}")
        for need in ("kind", "slot", "slots", "symbol_rate"):
            if need not in f:
                raise ConfigError(f"{where} needs {need!r}")
        if ("when" in f) == ("reserve" in f):
            raise ConfigError(f"{where} needs 'when' (another link says who sends) or 'reserve' (the senders do), one of them")
        if (c := f.get("count")) is not None and (set(c) - _COUNT or _COUNT - {"comment", "else"} - set(c)):
            raise ConfigError(f"{where}: \"count\" takes {', '.join(sorted(_COUNT - {'comment'}))} (else may be left out), not {', '.join(sorted(c))}")
        for rule in f.get("reserve", ()):
            if bad := sorted(set(rule) - _RULE):
                raise ConfigError(f"{where}: a reserve rule takes {', '.join(sorted(_RULE))}, not {', '.join(bad)}")
            if "after" not in rule:
                raise ConfigError(f"{where}: a reserve rule needs 'after', the slots from the message's to the reserved one")
        self.spec = f
        self.kinds = (f["kind"],) if isinstance(f["kind"], str) else tuple(f["kind"])
        self.seen = [] # (seconds: the slot's start, the message's fields)
        self.counted = [] # ("count": seconds, the number said there)
        self._plan = None

    def __repr__(self):
        return f"<plan Follower {self.name}: {len(self.seen)} slots heard>"

    def feed(self, m, Fs):
        """Take one message of the link followed, from a capture at Fs"""
        c = self.spec.get("count")
        if m.crc_ok is False or (m.kind not in self.kinds and (c is None or m.kind != c["kind"])):
            return
        payload = m.fields.get("payload") if isinstance(m.fields.get("payload"), dict) else {}
        fields = {k: v for k, v in {**payload, **m.fields}.items() if not isinstance(v, (dict, list))}
        sample = m.sample
        if self.spec.get("frame"):
            if m.start is None:
                raise ValueError(f"plan builder {self.name}: the {m.kind} message at sample {m.sample} has no frame start "
                                 "(Message.start): messages saved by an older version, or of another profile")
            sample = m.start
        t = sample/Fs + float(self.spec.get("at", 0.0))
        if c is not None and m.kind == c["kind"]:
            self.counted.append((t, int(_config.evaluate(c["value"], fields, f"plan builder {self.name}: count"))))
        if m.kind in self.kinds:
            self.seen.append((t, fields))
        self._plan = None

    def _numbered(self, t, fields):
        """A message's fields with the number "count" gives it, from the nearest message that says one"""
        c = self.spec.get("count")
        if c is None:
            return fields
        if not self.counted:
            return {**fields, c["as"]: c["else"]} if "else" in c else None
        at, n = min(self.counted, key=lambda x: abs(x[0] - t))
        return {**fields, c["as"]: (n + int(round((t - at)/float(c["every"])))) % int(c["mod"])}

    def clock(self, sample=0, Fs=1.0):
        """The plan's clock at a sample of the capture followed"""
        return sample/Fs*self.ticks

    @property
    def plan(self):
        if self._plan is None and self.seen:
            self._plan = self._build()
        return self._plan

    def _value(self, rule, key, default, fields):
        return int(_config.evaluate(str(rule.get(key, default)), {"slots": int(self.spec["slots"]), **fields},
                                    f"plan builder {self.name}: {key}"))

    def _claims(self, n, fields):
        """(slot, rule) for every slot a message heard in slot n speaks for"""
        f = self.spec
        if "when" in f:
            for rule in f["when"]:
                if _config.evaluate(rule.get("if", "True"), fields, f"plan builder {self.name}: if"):
                    yield n, rule
                    return
            return
        for rule in f["reserve"]:
            if _config.evaluate(rule.get("if", "True"), fields, f"plan builder {self.name}: if"):
                first = n + self._value(rule, "after", 0, fields)
                every = self._value(rule, "every", "slots", fields)
                for i in range(self._value(rule, "times", 1, fields)):
                    for j in range(self._value(rule, "length", 1, fields)):
                        yield first + i*every + j, rule

    def _build(self):
        f = self.spec
        slot, per = float(f["slot"]), int(f["slots"])
        t = np.array([s for s, _ in self.seen])
        k = np.round((t - t[0])/slot)
        t0 = float(np.median(t - k*slot)) # the grid: where the messages put slot 0
        start = int(round(t0*self.ticks)) + int(f.get("delay", 0))*int(round(slot*self.ticks))
        btu = int(round(slot*self.ticks))
        types, given = {}, {}
        for heard, (when, fields) in zip(k.astype(int), self.seen):
            fields = self._numbered(when, fields)
            if fields is None:
                continue
            for n, rule in self._claims(int(heard), fields):
                key = tuple(sorted((rule.get("fields") or {}).items()))
                tx = types.setdefault(key, len(types) + 1)
                owner = _config.evaluate(str(rule["owner"]), fields, f"plan builder {self.name}: owner") if "owner" in rule else 0
                given.setdefault(n//per, {})[n % per] = (owner, tx)
        if not types:
            return None
        p = Plan.load(self.name, {"clock": self.ticks,
            "tx_types": {str(i): {"fields": dict(key)} for key, i in types.items()},
            "frame_types": {"1": {"duration": per*btu, "time_units": per, "grid": [0.0], "sections": [[0, per - 1]],
                                  "btu": {"duration": btu, "symbol_rate": f["symbol_rate"], "bw": f.get("bw", f["symbol_rate"])}}},
            "sequences": {"0": {"start": start, "duration": per*btu, "centre": 0, "count": 0, "frames": [{"type": 1}]}}})
        for count, slots in given.items():
            lo, hi = min(slots), max(slots)
            p.assign(0, count, 0, [slots.get(j) for j in range(lo, hi + 1)], offset=lo)
        return p
