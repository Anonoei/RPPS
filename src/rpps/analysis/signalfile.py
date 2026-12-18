"""The signals file: what a capture holds and how each signal is received, in one JSON file

`rpps survey X -o signals.json` writes it, `rpps identify signals.json` fills it in.

    f = rp.analysis.SignalFile.load("signals.json")
    for s in f.signals:
        if (d := f.demod(s)) is not None:
            rx = rp.profile.Decoder.from_demod(d, f.source["Fs"], cf=f.source["cf"])

    {"rpps_signals": 1,
     "source": {"file": "capture.sigmf-data", "device": null, "format": null, "Fs": 20e6, "cf": 1250e6, "gain": null},
     "config": ["my_config"],
     "signals": [{"id": 1, "offset": -3.2e6, "width": 1.35e6, "demod": {"profile": "dvbs/qpsk_3_4"}}]}

source: where the samples came from, `file` (relative to this file) or `device`; format: of a raw file (null: cf32).
config: directories of definitions. A later survey of the same source keeps a signal's id.
offset, width: Hz from cf; snr [dB], baud, duty: as measured, for reading (baud null: no clear line). skip: neither
identified nor received. priority: a number [0]; the higher are identified and received first, and kept longest where
not all can be (`rpps monitor`). demod: how to receive it (rpps.analysis.identify, or written by hand); profile null: unknown,
`unsolved` then says the first step that was not found. pair: the id of the signal this one is the other direction of, on
its channel (a DECT handset under its base station); it is no box's of a survey. received: what `rpps monitor` got of it, over every time it
was received (messages, good, failed, bits, samples dropped). Identifying leaves a signal that has `demod` alone, so hand
edits stay. A key that is not known is warned about (rpps.errors.ConfigWarning) and dropped, so a file a newer RPPS wrote
still opens. `summary` in a demod is for reading: the signal in one line (rp.profile.summary).
"""
import json
import os
import re
import tempfile
import warnings
from pathlib import Path

from .. import _strings
from .._config.common import suggest
from .._sentinel import SENTINEL
from ..errors import ConfigWarning
from . import settings

_s = _strings.of(__name__)

VERSION = 1
SOURCE = ("file", "device", "format", "Fs", "cf", "gain")
SIGNAL = ("id", "offset", "width", "snr", "baud", "duty", "demod", "skip", "priority", "received", "capture", "pair")
RECEIVED = ("messages", "good", "failed", "bits", "dropped") # Counts `received` holds
RECEIVE = ("profile", "params", "offset", "baud", "bw", "inverted_spectrum") # What a Decoder takes of `demod`
DEMOD = (*RECEIVE, "solved", "unsolved", "summary", "analog")

def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)

def _known(obj, keys, where):
    if not isinstance(obj, dict):
        raise ValueError(_s.an_object_not(where=where, type_obj_name=type(obj).__name__))
    if unknown := sorted(set(obj) - set(keys)):
        said = ", ".join(f"{k!r}{suggest(k, keys)}" for k in unknown)
        warnings.warn(_s.unknown_keys_dropped(where=where, said=said), ConfigWarning, stacklevel=2)
        for k in unknown:
            del obj[k]

def check(obj):
    """ValueError for what is wrong with a signals file's object. Keys that are not known are warned about and taken
    out of it"""
    _known(obj, ("rpps_signals", "source", "config", "signals"), "signals file")
    if obj.get("rpps_signals") != VERSION:
        raise ValueError(_s.signals_file_rpps_signals_not(version=VERSION, obj_get_rpps_signals=obj.get('rpps_signals')))
    source = obj.get("source")
    _known(source, SOURCE, "source")
    if (source.get("file") is None) == (source.get("device") is None):
        raise ValueError(_s.source_a_file_or_a_device())
    if not _number(source.get("Fs")) or source["Fs"] <= 0:
        raise ValueError(_s.source_fs_a_sample_rate_above())
    if not isinstance(obj.get("config", []), list):
        raise ValueError(_s.config_a_list_of_directories())
    ids = set()
    for s in obj.get("signals", []):
        _known(s, SIGNAL, "signal")
        i = s.get("id")
        where = f"signal {i}"
        if not isinstance(i, int) or i in ids:
            raise ValueError(_s.id_a_whole_number_no_other(where=where))
        ids.add(i)
        if not _number(s.get("offset")) or not _number(s.get("width")) or s["width"] <= 0:
            raise ValueError(_s.offset_and_width_hz(where=where))
        if "pair" in s and not isinstance(s["pair"], int):
            raise ValueError(_s.pair_a_signal_s_id(where=where))
        if "priority" in s and not _number(s["priority"]):
            raise ValueError(_s.priority_a_number(where=where))
        if "received" in s:
            _known(s["received"], RECEIVED, f"{where} received")
            if not all(_number(v) for v in s["received"].values()):
                raise ValueError(_s.received_counts(where=where))
        d = s.get("demod")
        if d is not None:
            _known(d, DEMOD, f"{where} demod")
            if "profile" not in d:
                raise ValueError(_s.demod_profile_null_unknown(where=where))
            if not isinstance(d.get("params", {}), dict):
                raise ValueError(_s.demod_params_an_object(where=where))

class SignalFile:
    """A signals file (see the module): `source`, `config`, `signals` (dicts, as in the file); `path`: where it is,
    None for one not read from or written to a file"""
    def __init__(self, source, signals=(), config=(), path=None):
        self.source = {k: source.get(k) for k in SOURCE} if set(source) <= set(SOURCE) else dict(source)
        if self.source.get("cf") is None:
            self.source["cf"] = 0.0
        self.signals, self.config = [dict(s) for s in signals], [str(c) for c in config]
        self.path = None if path is None else Path(path)
        self._high = 0 # (ids given: one is not given again while this object lives)
        self._looked, self._steady = 0, [] # `_follow`'s: surveys taken, and pieces seen: [(lo, hi), [the surveys], [those with their signal whole]]
        self._whole = {} # ... and {id: the survey that last boxed it whole}
        check(self.to_dict())

    @classmethod
    def from_dict(cls, obj, path=None):
        check(obj)
        return cls(obj["source"], obj.get("signals", []), obj.get("config", []), path)

    @classmethod
    def load(cls, path):
        path = Path(path)
        try:
            obj = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: {e}") from None
        try:
            return cls.from_dict(obj, path)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None

    def to_dict(self):
        return {"rpps_signals": VERSION, "source": self.source, "config": self.config, "signals": self.signals}

    def text(self):
        """The file's contents: a signal a line"""
        lines = ["{", f'  "rpps_signals": {VERSION},', f'  "source": {json.dumps(self.source)},',
                 f'  "config": {json.dumps(self.config)},', '  "signals": [']
        lines += [",\n".join(f"    {json.dumps(s)}" for s in self.signals)] if self.signals else []
        return "\n".join([*lines, "  ]", "}"]) + "\n"

    def save(self, path=None):
        """Write it (at once: a reader never sees half a file). path: default where it came from"""
        path = self.path if path is None else Path(path)
        if path is None:
            raise ValueError(_s.save_give_a_path())
        check(self.to_dict())
        # (a name of this writer's own: two never write into one; on the disk before it takes the place)
        f = tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False)
        part = Path(f.name)
        try:
            with f:
                f.write(self.text())
                f.flush()
                os.fsync(f.fileno())
            part.chmod(0o666 & ~_umask()) # (a temporary file is the writer's alone)
            part.replace(path) # (closed first: Windows renames no file that is open)
        finally:
            part.unlink(missing_ok=True)
        self.path = path

    # ---- the source

    @property
    def file(self):
        """The source's file as a path (relative ones from where this file is), None for a device"""
        f = self.source.get("file")
        if f is None:
            return None
        f = Path(f)
        return f if f.is_absolute() or self.path is None else self.path.parent/f

    def open(self, seconds=1.0):
        """The source as an rp.source Source. A device: `seconds` of it captured first (identifying reads slower than a
        radio gives)"""
        from .. import source as sources
        s = self.source
        Fs, cf = s["Fs"], s["cf"]
        if s.get("device") is not None:
            from pysdrlib import targets
            kw = {"sample_format": s.get("format") or "cf32"} if targets.is_stream(s["device"]) else {}
            dev = sources.Device(s["device"], cf=cf, Fs=Fs, rx_gain=s.get("gain"), **kw)
            return sources.Memory.capture(dev, int(seconds*Fs))
        name = str(self.file)
        from pysdrlib.file.sigmf import is_sigmf
        if is_sigmf(name):
            return sources.SigMF(name)
        if name.endswith(".npy"):
            import numpy as np
            return sources.Memory(np.load(name), Fs=Fs, cf=cf)
        return sources.File(sources.formats.of(name, s.get("format")), name, Fs=Fs, cf=cf)

    # ---- the signals

    def demod(self, signal):
        """What rp.profile.Decoder.from_demod takes for a signal, None for one skipped or without a profile"""
        d = signal.get("demod")
        if signal.get("skip") or not d or not d.get("profile"):
            return None
        out = {k: d[k] for k in RECEIVE if d.get(k) is not None}
        out.setdefault("offset", signal["offset"])
        return out

    def summary(self):
        """What the file's signals with a `demod` or `received` come to, a channel each (ids of one profile within half
        the narrower width are one; ids without a profile join the channel they are on):
        [{"offset", "profile" (None: not identified), "ids", "received": counts summed}], by offset"""
        named = lambda s: (s.get("demod") or {}).get("profile")
        known = [s for s in self.signals if s.get("demod") is not None or "received" in s]
        channels = []
        for s in sorted(known, key=lambda s: (named(s) is None, s["id"])): # (those with a profile first)
            name = named(s)
            for c in channels:
                if (name is None or c["profile"] == name) and \
                        abs(c["offset"] - s["offset"]) <= 0.5*min(c["width"], s["width"]):
                    break
            else:
                c = {"offset": s["offset"], "width": s["width"], "profile": name, "ids": [], "received": {}}
                channels.append(c)
            c["ids"].append(s["id"])
            for k, v in s.get("received", {}).items():
                c["received"][k] = c["received"].get(k, 0) + v
        return [{k: c[k] if k != "ids" else sorted(c[k]) for k in ("offset", "profile", "ids", "received")}
                for c in sorted(channels, key=lambda c: c["offset"])]

    def groups(self):
        """The signals that are one thing over several channels, by what their profiles' links say (rp.links):
        [{"kind", "profile", "ids", "offsets"}]. kind "hopping": a profile whose transmitters change channel between
        packets, on the channels it was found on; "network": one whose access shares slots out over several carriers
        (MF-TDMA), on its carriers. Fewer than two channels are no group"""
        from .._config.links import link_of, link_properties
        named = {}
        for s in self.signals:
            profile = (s.get("demod") or {}).get("profile")
            if profile and not s.get("skip"):
                named.setdefault(profile, []).append(s)
        out = []
        for profile, found in sorted(named.items()):
            channels = []
            for s in sorted(found, key=lambda s: s["offset"]):
                if not channels or s["offset"] - channels[-1][0]["offset"] > 0.5*min(s["width"], channels[-1][0]["width"]):
                    channels.append([s])
                else:
                    channels[-1].append(s)
            if len(channels) < 2:
                continue
            try:
                link = link_of("profile", profile)
            except Exception: # (written by hand, naming no profile there is)
                continue
            access = link_properties(link, "access", "carriers"), link_properties(link, "access", "timing")
            if "many" in access[0] and "scheduled" in access[1]:
                kind = "network"
            elif "between-packets" in link_properties(link, "hopping", "retunes"):
                kind = "hopping"
            else:
                continue
            out.append({"kind": kind, "profile": profile, "ids": sorted(s["id"] for s in found),
                        "offsets": [c[0]["offset"] for c in channels]})
        return out

    def add(self, offset, width, **said):
        """A signal not out of a survey -> its entry, with an id of its own. said: the entry's other keys (`demod`, ...)"""
        entry = {"id": self._next_id(), "offset": float(offset), "width": float(width), **said}
        self.signals = [*self.signals, entry] # (a new list: a reader of the old one goes on with it)
        return entry

    def _next_id(self):
        self._high = max([self._high, *(s["id"] for s in self.signals)]) + 1
        return self._high

    def update(self, survey, near=False, keep=()):
        """Take a survey of the source: a signal found again keeps its id, `demod` and `skip` and gets the new
        measurements; a new one is added. One not found stays if it has `demod`, `skip` or `received` or is in `keep`
        (ids), else goes. `self.found`: the ids found

        near: a stream followed (rp.analysis.Monitor), one id a signal over its bursts, whose boxes come whole, short or
        in pieces. A box is the signal whose band it overlaps most (settings.signalfile.OVERLAP of the two together), and
        that signal's `offset` and `width` follow its boxes slowly (EXTENT), staying put once it has a `demod`. A box
        that is no signal's and lies in one's band (INSIDE) is a piece of it: that signal is found, and no other is
        added, unless the piece stays where it is (STEADY of the last LOOKS surveys: a carrier of its own)"""
        old = list(self.signals)
        own = [s for s in old if "pair" not in s] # (the other direction of one, on its channel: the boxes there are that one's)
        found, new = self._follow(own, survey) if near else self._match(own, survey)
        self.found = set(found)
        covers = [s for s in own if s.get("demod") is not None or s.get("skip")]
        rest = [s for s in old if s["id"] not in found]
        kept = [s for s in rest if s in covers or "received" in s or "priority" in s or "pair" in s or s["id"] in keep]
        for entry in sorted(new, key=lambda s: s["offset"]):
            lo, hi = entry["offset"] - entry["width"]/2, entry["offset"] + entry["width"]/2
            if any(lo <= s["offset"] <= hi for s in covers): # (a box over what identify split or fitted another way)
                continue
            self._high = max([self._high, *(s["id"] for s in self.signals), *found]) + 1
            found[self._high] = {"id": self._high, **entry}
            if near:
                self._whole[self._high] = self._looked
            self.found.add(self._high)
        self.signals = sorted([*found.values(), *kept], key=lambda s: s["id"])
        return self

    def _match(self, old, survey):
        """-> ({id: entry} of those found again, [measurements] of the new): by center and width"""
        found, new = {}, []
        for sig in sorted(survey, key=lambda s: -(s.snr or 0.0)): # (the strongest choose first)
            same = [s for s in old if s["id"] not in found and _same(s, sig.mid, sig.width)]
            if not same:
                new.append(_measured(sig))
                continue
            was = min(same, key=lambda s: abs(s["offset"] - sig.mid))
            found[was["id"]] = _again(was, _measured(sig))
        return found, new

    def _follow(self, old, survey):
        """`_match` of a stream followed (`update`'s near)"""
        s = settings.signalfile
        self._looked += 1
        boxes = [_measured(sig) for sig in sorted(survey, key=lambda s: -(s.snr or 0.0))]
        pairs = []
        for i, box in enumerate(boxes):
            for k, was in enumerate(old):
                both = _both(box, was)
                if both > 0 and (share := both/(box["width"] + was["width"] - both)) >= s.OVERLAP:
                    pairs.append((share, i, k))
        found, taken = {}, set()
        for _, i, k in sorted(pairs, reverse=True):
            was = old[k]
            if i in taken or was["id"] in found:
                continue
            box = dict(boxes[i])
            for key in ("offset", "width"): # (not each box's own: the signal's band, as its boxes have it over time)
                box[key] = was[key] if was.get("demod") is not None else was[key] + s.EXTENT*(box[key] - was[key])
            found[was["id"]] = _again(was, box)
            taken.add(i)
            self._whole[was["id"]] = self._looked
        whole = set(found)
        new = []
        for i, box in enumerate(boxes):
            if i in taken:
                continue
            of = [was for was in old if _both(box, was) >= s.INSIDE*box["width"]]
            was = min(of, key=lambda s: s["width"]) if of else None
            if was is not None and ((was.get("demod") or {}).get("analog") or not self._stays(box, was["id"], was["id"] in whole)):
                found.setdefault(was["id"], was)
            else:
                new.append(box)
        self._steady = [p for p in self._steady if p[1][-1] > self._looked - s.LOOKS]
        return found, new

    def fold(self, id):
        """Make one signal of an analog one (`demod`'s "analog": an FM broadcast station) and of the others in its band:
        the lowest id of the station keeps it, the rest go but those with a profile or anything said of them
        -> (the id kept, [the ids gone])"""
        mine = next(s for s in self.signals if s["id"] == id)
        S = settings.broadcast
        stations = [s for s in self.signals if (s.get("demod") or {}).get("analog")
                    and abs(s["offset"] - mine["offset"]) <= S.SAME]
        keep = min(stations, key=lambda s: s["id"])
        gone = [s for s in self.signals if s is not keep and not (s.get("demod") or {}).get("profile")
                and not any(k in s for k in ("skip", "priority", "received", "pair"))
                and abs(s["offset"] - keep["offset"]) + s["width"]/2 <= S.REACH + S.SAME]
        self.signals = [s for s in self.signals if s not in gone]
        return keep["id"], [s["id"] for s in gone]

    def _stays(self, box, of, whole):
        """Whether a piece of signal `of` is a carrier of its own: where it is for most of the last surveys, and there
        with that signal (`whole`: boxed whole in this survey) or long after it. One that is only there instead of it is
        that signal as it sometimes looks"""
        s = settings.signalfile
        lo, hi = box["offset"] - box["width"]/2, box["offset"] + box["width"]/2
        for p in self._steady:
            both = min(hi, p[0][1]) - max(lo, p[0][0])
            if both > 0 and both >= 0.5*(hi - lo + p[0][1] - p[0][0] - both):
                break
        else:
            p = [(lo, hi), [], []]
            self._steady.append(p)
        if not p[1] or p[1][-1] != self._looked:
            p[1].append(self._looked)
            if whole:
                p[2].append(self._looked)
        p[1] = p[1][-s.LOOKS:]
        p[2] = [n for n in p[2] if n >= p[1][0]]
        if sum(n > self._looked - s.LOOKS for n in p[1]) < s.STEADY*s.LOOKS:
            return False
        last = self._whole.get(of) # (None: never boxed whole here, as one from an earlier run's file)
        if len(p[2]) < s.TOGETHER*len(p[1]) and last is not None and self._looked - last < s.ALONE:
            return False
        self._steady.remove(p)
        return True

    def identify(self, ids=None, redo=False, samples=SENTINEL, capture=1.0, report=None, save=True, source=None, **kw):
        """Fill in `demod` (rpps.analysis.identify.signals), the file written after each signal

        What stands on a signal's box (a carrier on a raised floor) is identified with it.

        ids: only these signals; redo: also those that have `demod`; skipped ones are left. samples: the survey's [settings.capture.FRAMES frames of settings.capture.BIN_HZ, settings.capture.SAMPLES at least];
        capture: seconds of a device; report(id, SignalID): each as it is done; save: False leaves the file as it was;
        source: the samples to use in the file's source's place (an rp.source.Source);
        kw: identify.signals' own (jobs, seconds, blind, progress, paths, tags, ...).
        -> {id: SignalID}"""
        from .. import _config
        from .identify import signals as run
        from .survey import Signal, survey
        for d in self.config:
            _config.add_config_path(d if self.path is None else str(self.path.parent/d))
        todo = [s for s in self.signals if not s.get("skip") and (redo or s.get("demod") is None)
                and (ids is None or s["id"] in ids)]
        if ids is not None and (missing := sorted(set(ids) - {s["id"] for s in self.signals})):
            raise ValueError(_s.no_signal_have(missing=missing, sorted_s_id=sorted((s['id'] for s in self.signals))))
        if not todo:
            return {}
        src = self.open(capture) if source is None else source
        sv = survey(src, samples=samples)
        boxes, picked, owner = list(sv), [], {}
        for s in todo: # The survey's own box where it finds the signal again: it knows more of it (bursts, what it holds)
            near = [i for i, b in enumerate(boxes) if i not in owner and _same(s, b.mid, b.width)]
            if near:
                i = min(near, key=lambda i: abs(boxes[i].mid - s["offset"]))
            else: # (written by hand, or no longer found: as the file has it)
                i = len(boxes)
                boxes.append(Signal(s["offset"], s["width"], sv.floor, 0.0, s.get("snr"), duty=s.get("duty"),
                                    Fs=src.Fs, cf=self.source["cf"], bin_hz=sv.bin_hz))
            owner[i] = s["id"]
            picked.append(i)
        for i in list(picked): # What stands on a box: it may be only the floor under the signal looked for
            for j, b in enumerate(boxes):
                if j not in owner and b.over is boxes[i]:
                    owner[j] = owner[i]
                    picked.append(j)
        done, taken, progress = {}, set(), kw.pop("progress", None)

        def each(ev):
            if progress is not None:
                progress(ev)
            if ev.kind != "done":
                return
            p = ev.profile
            at = re.match(r"signal (\d+)", p.name)
            if at is None or int(at[1]) not in owner:
                return
            i = self._take(owner[int(at[1])], p, taken)
            done[i] = p
            if save and self.path is not None:
                self.save()
            if report is not None:
                report(i, p)

        run(src, signals=picked, survey=boxes, progress=each, **kw)
        return done

    def _take(self, parent, p, taken):
        """Put what identify made of signal `parent` into the file -> the id it went to"""
        d = {"profile": None}
        if p.demod is not None:
            d = dict(p.demod)
        d["solved"] = bool(p.solved)
        if said := p.summary:
            d["summary"] = said
        if p.unsolved is not None:
            d["unsolved"] = f"{p.unsolved.kind}: {p.unsolved.what}"
        if p.analog:
            d["analog"] = p.analog
        sig = p.signal
        split = "." in p.name.split(":")[0]
        at = next((n for n, s in enumerate(self.signals) if s["id"] == parent), None)
        if split and parent in taken: # Another carrier of one box: a signal of its own
            entry = {"id": self._next_id(), "offset": float(sig.mid), "width": float(sig.width), "demod": d}
            self.signals.append(entry)
            return entry["id"]
        if at is None: # (joined into another signal before its own result came)
            return parent
        entry = self.signals[at]
        if parent in taken: # What stands on a box, and the box: the entry is what has a profile
            if entry["demod"].get("profile"):
                if not d.get("profile"):
                    return parent
                self.signals.append({"id": self._next_id(), "offset": float(sig.mid), "width": float(sig.width), "demod": d})
                return self.signals[-1]["id"]
            if not d.get("profile"):
                return parent
            entry["offset"], entry["width"] = float(sig.mid), float(sig.width)
        entry["demod"] = d
        taken.add(parent)
        joined = getattr(sig, "merged", None)
        if split or joined:
            entry["offset"], entry["width"] = float(sig.mid), float(sig.width)
        if p.analog: # (a box may be a piece of the station: the entry is the station)
            entry["offset"], entry["width"] = float(p.station), float(settings.broadcast.WIDTH)
        if joined: # Boxes identify found to be one signal
            gone = [s for s in self.signals if s["id"] != parent and not s.get("skip")
                    and any(_same(s, mid, width) for mid, width in joined[0])]
            for s in gone:
                self.signals.remove(s)
        return parent

def _umask():
    mask = os.umask(0)
    os.umask(mask)
    return mask

def _measured(sig):
    """A survey's box as the file's measurements"""
    return {"offset": float(sig.mid), "width": float(sig.width),
            "snr": None if sig.snr is None else round(float(sig.snr), 1),
            "baud": None if sig.baud_est is None else float(sig.baud_est),
            "duty": None if sig.duty is None else round(float(sig.duty), 3)}

def _again(was, entry):
    """A signal found again: the new measurements, with what was said of it"""
    return {"id": was["id"], **entry, **{k: was[k] for k in ("demod", "skip", "priority", "received", "capture", "pair") if k in was}}

def _both(a, b):
    """The width [Hz] two entries' bands share"""
    return min(a["offset"] + a["width"]/2, b["offset"] + b["width"]/2) \
        - max(a["offset"] - a["width"]/2, b["offset"] - b["width"]/2)

def _same(entry, mid, width):
    """Whether a box is the file's signal: center within half its width, widths within 3 to 4"""
    return abs(entry["offset"] - mid) <= 0.5*width and 0.75 <= width/entry["width"] <= 4/3
