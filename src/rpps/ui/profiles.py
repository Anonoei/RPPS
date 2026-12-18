"""The profiles there are and what each does: the Profiles view's side of the page

    listing()                        # every profile with its link and tags, and what their values mean
    shown("profile/ais/vhf")         # one definition: its chart (rp.profile.chart) and its source
    shown("crc/crc32_ieee")          # any definition a chart names

`definitions` lists the other definitions there are, `tried` runs a profile on what it transmits, `laid_out` places a
decoded frame's fields among its bits, `near` says which profiles a signal may be and `created` starts a profile of
your own from one there is.

Nothing is worked out here: a profile is described by `rp.profile.info`, a definition by `rp.profile.chart`, a run is
`rp.profile.trace`, a frame's fields are `rp.profile.layout`'s and the profiles near a signal `catalogue.explain`'s. The page
groups what `listing` gives into its tree. A reference comes from a browser, so it is checked before it is looked up,
and no answer carries a path of the server's"""
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from .. import _config, _env, _strings
from ..profile import chart, split_ref
from ..profile.catalogue import info
from . import previews, settings
from ._log import refused
from .workbench import profiles

_s = _strings.of(__name__)

def _about(comment):
    from ..profile import first_sentence
    return first_sentence(comment)

def listing():
    """{"profiles": [{"name", "about" (the comment's first sentence), "comment", "standard", "tags", "link": {field: [values]}}], "link": link.json's fields,
    "tags": tags.json's}. A profile of your own that does not read is listed with why ("error")"""
    out = []
    for name in profiles():
        try:
            i = info(name)
        except Exception as e: # (one that does not read is said in its place: the others are still listed)
            refused(f"profiles: {name}", e)
            out.append({"name": name, "about": "", "comment": "", "standard": "", "tags": [], "link": {}, "error": type(e).__name__})
            continue
        out.append({"name": name, "about": _about(i.comment), "comment": " ".join(i.comment) if isinstance(i.comment, list) else i.comment or "", "standard": i.ref or "", "tags": i.tags, "link": i.link})
    return {"profiles": out, "link": _config.links(), "tags": _config.tags()}

def _checked(ref):
    """(domain, name) of a browser's reference. ValueError: it is no definition's"""
    parts = str(ref).split("/")
    if any(p in ("", ".", "..") or "\\" in p or "\0" in p for p in parts):
        raise ValueError(_s.not_a_definition_s_name(ref=ref))
    try:
        return split_ref(ref)
    except FileNotFoundError:
        raise ValueError(_s.no_such_definition(ref=ref)) from None

def _named(file):
    """A definition's file as the page may be told it: shipped ones below config/, your own by name alone"""
    return file if not Path(file).is_absolute() else Path(file).name

def _source(domain, name):
    """The definition as written: a file of its own as it is, one of several in a file as JSON"""
    file = _config.find(domain, name)
    if isinstance(file, Path) and file.is_file() and file.stem == name.split("/")[-1]:
        return file.read_text(encoding="utf-8")
    return json.dumps(_config.expand(file), indent=1)

def shown(ref):
    """{"ref", "chart": Chart.data, "graph": Chart.graph (a profile with steps), "source": text} of a definition: a profile as "profile/<family>/<mode>" (or its name
    alone), any other as "<resource>/<name>\""""
    domain, name = _checked(ref)
    # (a value JSON has no name for, as an infinite default, is null)
    made = chart(f"{domain}/{name}")
    data = json.loads(made.json(), parse_constant=lambda _: None)
    for d in (data, *data["definitions"].values()):
        d["file"] = _named(d["file"])
    for root in _config.roots(): # (a loading error may name the file)
        if "error" in data:
            data["error"] = data["error"].replace(f"{Path(root).resolve()}/", "").replace(f"{root}/", "")
    flow = None
    if data["steps"]:
        flow = made.graph()
        del flow["steps"] # (a node says which step it is by its id: the chart has them)
    return {"ref": str(ref), "chart": data, "graph": flow, "source": _source(domain, name), "preview": _preview(domain, name)}

def _raw(text):
    """The keys a file as written has (none: it is not one object)"""
    try:
        got = json.loads(text)
    except ValueError:
        return set()
    return set(got) if isinstance(got, dict) else set()

def sources(ref, uses=()):
    """{"ref", "files": [{"ref", "role", "file", "text", "resolved", "origin", "cut"}], "left_out"}: the files a definition is
    made of, to read together. The definition first (role "this"), those it extends nearest first ("extends"), then the
    definitions `uses` names, which the page has from the chart ("uses"). "text" is a file as written, "resolved" what
    it comes to with what it extends merged, and "origin" of the first, which file each key of the resolved is from (a
    key it has itself is its own). The text of all is `settings.profiles.SOURCE_BYTES` at most: what is past it is cut"""
    from ..profile import file_name, parents
    domain, name = _checked(ref)
    made = [(f"{domain}/{name}", "this")]
    start = _config.find(domain, name)
    if isinstance(start, Path):
        made += [(p, "extends") for p in parents(start)]
    if not isinstance(uses, (list, tuple)):
        raise ValueError(_s.not_a_definition_s_name(ref=uses))
    wanted = [str(u) for u in uses][:settings.profiles.SOURCE_FILES]
    made += [(u, "uses") for u in dict.fromkeys(wanted) if u not in {r for r, _ in made}]
    left, files, raws = settings.profiles.SOURCE_BYTES, [], {}
    for i, (r, role) in enumerate(made):
        d, n = _checked(r)
        file = _config.find(d, n)
        text = _source(d, n)
        raws[r] = _raw(text)
        try:
            resolved = json.dumps(_config.expand(file), indent=1, default=str)
        except Exception as e: # (one that does not read: what it says is shown in its place)
            refused(f"sources: {r}", e)
            resolved = ""
        shown = {"ref": r, "role": role, "file": _named(file_name(file)), "text": text[:max(left, 0)],
                 "resolved": resolved[:max(left - len(text), 0)], "cut": len(text) + len(resolved) > max(left, 0)}
        left -= len(text) + len(resolved)
        files.append(shown)
    own = made[0][0]
    chain = [r for r, role in made if role in ("this", "extends")]
    try:
        keys = json.loads(files[0]["resolved"] or "{}")
    except ValueError: # (cut)
        keys = {}
    files[0]["origin"] = {k: next((r for r in chain if k in raws[r]), own) for k in keys} if isinstance(keys, dict) else {}
    return {"ref": str(ref), "files": files, "left_out": max(len(uses) - len(wanted), 0)}

def definitions():
    """{"refs": ["crc/crc16_x25", ...]}: every definition there is but the profiles"""
    out = []
    for domain in _config.domains():
        if domain == "profile":
            continue
        for folder, names in _config.ls(domain).items():
            out += [f"{domain}/{n}" if folder == domain else f"{domain}/{folder}/{n}" for n in names]
    return {"refs": sorted(out)}

# ---- what a definition looks like, for the few that are easier seen than read: resource -> (what it is loaded as, raw) -> a preview

def _points(obj, raw):
    pts = np.asarray(obj.points, complex).reshape(-1)
    bits = int(obj.bits_per_symbol)
    labels = np.asarray(obj.labels).reshape(-1) if np.size(obj.labels) == pts.size else np.arange(pts.size)
    return {"show": "points", "points": [[float(z.real), float(z.imag), format(int(v), f"0{bits}b")] for z, v in zip(pts, labels)]}

def _word(obj, raw):
    chips = getattr(obj, "chips", None) # (a spreading code: its first; a chip of -1 is a one)
    bits = (np.atleast_2d(chips)[0].real < 0 if chips is not None else np.asarray(getattr(obj, "bits", ()))).astype(int).reshape(-1)
    if not 1 < bits.size <= settings.profiles.CORRELATION:
        return None
    x = 1.0 - 2.0*bits
    return {"show": "word", "bits": "".join(map(str, bits)), "values": (np.correlate(x, x, "full")/bits.size).tolist()}

def _taps(obj, raw):
    taps = getattr(obj, "taps", None)
    taps = np.asarray(taps(sps=settings.profiles.SPS) if callable(taps) else taps)
    if taps.ndim != 1 or not 1 < taps.size <= settings.profiles.TAPS:
        return None
    return {"show": "curve", "values": np.real(taps).astype(float).tolist()}

def _fields(obj, raw):
    out = []
    for part, key in (("header", "fields"), ("payload", "payload_fields")):
        for f in raw.get(key) or ():
            bits = f.get("bits", 8*f["bytes"] if isinstance(f.get("bytes"), int) else f.get("bytes"))
            out.append({"part": part, "name": f.get("name", ""), "bits": None if bits is None else str(bits),
                        "if": str(f.get("if", "")), "values": {str(k): str(v) for k, v in (f.get("enum") or {}).items()}})
    return {"show": "fields", "fields": out} if out else None

PREVIEWS = {"sequence": _word, "header": _fields, "frame": _fields} # (the others are previews.py's)

def _preview(domain, name):
    if domain == "profile": # (its page says what it is already: it has what it does, when asked for)
        got = {"show": "parts", "parts": []}
    else:
        got = _drawn(domain, name) or previews.outline(domain, name)
    try:
        if got and previews.behaves(domain, _config.expand(_config.find(domain, name))):
            got = {**got, "behavior": True} # (what it does is made when asked for)
    except Exception:
        pass
    return got

def _drawn(domain, name):
    if domain in previews.BUILDERS or domain in previews.OUTLINED:
        return previews.of(domain, name)
    draw = PREVIEWS.get(domain)
    if draw is None:
        return None
    raw = _config.expand(_config.find(domain, name))
    obj = None
    if draw is not _fields:
        try:
            obj = _config.load(domain, name, example=True)
        except Exception: # (one that needs what only its user knows has no picture)
            return None
    try:
        return draw(obj, raw)
    except Exception: # (a picture is extra: a definition it cannot be made of is still shown)
        return None

# ---- a profile on what it transmits

_TRY = """
import json, sys
import rpps as rp
asked = json.load(sys.stdin)
send = asked["send"]
if "payload" in send:
    send["payload"] = bytes.fromhex(send["payload"])
t = rp.profile.trace(asked["name"], loopback=send or True, noise=asked["noise"], show=asked["show"])
said = {"rows": t.rows, "messages": t.messages, "shown": t.kept, "why": t.why, "first_empty": t.first_empty}
if t.sent is not None:
    from rpps.ui import previews
    said["spectrum"] = previews.spectrum(t.sent, t.Fs)
print("\\n" + json.dumps(said, default=str))
"""

def _sending(msg):
    """(what to send in place of the profile's test data, the noise) as the page asks: {"kind": "hex" | "text", "text",
    "frames", "fields": {name: value}, "noise": a name of settings.profiles.NOISE}, each left out for the profile's own"""
    from .generator import number, payload
    send = {}
    text = str(msg.get("text") or "")
    if text:
        data = payload(msg.get("kind", "text"), text)
        if len(data) > settings.profiles.TRY_BYTES:
            raise ValueError(_s.data_bytes_at_most(settings_profiles_try_bytes=settings.profiles.TRY_BYTES))
        send["payload"] = data.hex()
    frames = msg.get("frames")
    if frames not in (None, ""):
        if not str(frames).isdigit() or not 1 <= int(frames) <= settings.profiles.TRY_FRAMES:
            raise ValueError(_s.frames_1_to(settings_profiles_try_frames=settings.profiles.TRY_FRAMES))
        send["frames"] = int(frames)
    fields = msg.get("fields") or {}
    if not isinstance(fields, dict):
        raise ValueError(_s.header_fields_a_name_and_a())
    if fields:
        send["fields"] = {str(k): number(v) for k, v in fields.items()}
    noise = settings.profiles.NOISE.get(str(msg.get("noise") or "low"))
    if noise is None:
        raise ValueError(_s.noise_is_one_of(join_settings_profiles=', '.join(settings.profiles.NOISE)))
    return send, noise

def tried(ref, msg=None):
    """{"ref", "rows", "messages", "shown", "why", "first_empty"}: `rp.profile.trace` of the profile on its own
    transmission, of its test data or of what `msg` says to send (`_sending`). In a process of its own, ended after
    settings.profiles.TRY_SECONDS"""
    domain, name = _checked(ref)
    if domain != "profile":
        raise ValueError(_s.only_a_profile_can_be_run(ref=ref))
    send, noise = _sending(msg or {})
    asked = json.dumps({"name": name, "send": send, "noise": noise, "show": settings.profiles.TRY_MESSAGES})
    env = _child_env()
    try:
        ran = subprocess.run([sys.executable, "-c", _TRY], input=asked, env=env,
                             capture_output=True, text=True, timeout=settings.profiles.TRY_SECONDS)
    except subprocess.TimeoutExpired:
        raise ValueError(_s.did_not_finish_in_s_try(name=name, settings_profiles_try_seconds=settings.profiles.TRY_SECONDS)) from None
    if ran.returncode:
        last = (ran.stderr.strip().splitlines() or ["it ended without saying why"])[-1]
        raise ValueError(_s.could_not_be_run(name=name, last=last))
    return {"ref": str(ref), "sent": send.get("payload"), **json.loads(ran.stdout.strip().splitlines()[-1])}

_BEHAVE = """
import json, math, sys
import rpps as rp
asked = json.load(sys.stdin)
levels, tries = asked["levels"], asked["tries"]
got = []
for i, db in enumerate(levels):
    amplitude = 10**(-db/20)
    ok = 0
    for _ in range(tries):
        try:
            t = rp.profile.trace(asked["name"], loopback=True, noise=amplitude, show=0)
            ok += bool(sum(len(v) for v in t.messages.values()) if isinstance(t.messages, dict) else t.messages)
        except Exception:
            pass
    got.append(ok/tries)
    print(json.dumps({"progress": (i + 1)/len(levels), "text": f"sent {tries} transmissions with the noise {db:g} dB under the signal"}), flush=True)
print(json.dumps({"levels": levels, "received": got}), flush=True)
"""

def _child_env():
    import rpps
    return _env.child(PYTHONPATH=str(Path(rpps.__file__).parents[1]),
                      RPPS_CONFIG=os.pathsep.join(str(r) for r in _config.roots() if r != _config.PATH_CONFIG),
                      RPPS_CONFIG_SHIPPED="1" if _config.PATH_CONFIG in _config.roots() else "0")

_BEHAVE_DEFINITION = """
import json, sys
from rpps.ui import previews
asked = json.load(sys.stdin)
def say(fraction, text):
    print(json.dumps({"progress": float(fraction), "text": text}), flush=True)
try:
    done = previews.behavior(asked["domain"], asked["name"], say)
except Exception as e:
    print(json.dumps({"error": str(e) or type(e).__name__}), flush=True)
else:
    print(json.dumps({"preview": done}), flush=True)
"""

def _run_child(script, asked, progress):
    """The last line a child process running `script` printed, as JSON, where it ended without an error; its lines of progress go to
    `progress(fraction, text)`, which is also called every BEHAVE_POLL seconds in between, so that a run given up on (it raises
    previews.Stopped) ends the child at once, however long it is in the middle of one thing"""
    lines = queue.Queue()
    with subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          env=_child_env()) as run:
        run.stdin.write(json.dumps(asked))
        run.stdin.close()
        def read():
            for line in run.stdout:
                lines.put(line)
            lines.put(None)
        threading.Thread(target=read, daemon=True).start()
        errors = []
        threading.Thread(target=lambda: errors.extend(run.stderr), daemon=True).start() # (drained as it comes: a full pipe would stop the child)
        last, seen = None, (0.0, "starting")
        try:
            while True:
                try:
                    line = lines.get(timeout=settings.profiles.BEHAVE_POLL)
                except queue.Empty:
                    progress(*seen) # (it raises previews.Stopped if the run was given up on)
                    continue
                if line is None:
                    break
                last = json.loads(line)
                if "progress" in last:
                    seen = (last["progress"], last["text"])
                    progress(*seen)
        finally:
            if run.poll() is None:
                run.kill()
        problem = "".join(errors).strip().splitlines()
    return last, (problem or [""])[-1]

def _behave_profile(name, progress):
    """A profile's loopback sent again and again at falling noise: how often its message is received against how far the noise is under the signal"""
    levels = list(range(settings.profiles.BEHAVE_TOP, settings.profiles.BEHAVE_BOTTOM - 1, -settings.profiles.BEHAVE_STEP))
    last, why = _run_child(_BEHAVE, {"name": name, "levels": levels, "tries": settings.profiles.BEHAVE_TRIES}, progress)
    if not last or "received" not in last:
        raise ValueError(_s.could_not_be_run(name=name, last=why or "it ended without saying why"))
    x = list(reversed(last["levels"])) # (the SNR rises to the right)
    y = list(reversed(last["received"]))
    return {"show": "parts", "parts": [{"show": "lines", "xname": "signal over noise (dB, amplitude)", "yname": "transmissions received", "x": x, "ylim": [0, 1], "log": False,
            "series": [{"name": f"{name} (of {settings.profiles.BEHAVE_TRIES} loopbacks a point)", "y": y}],
            "label": "How often its own transmission is received back through noise, measured with its own receiver: the further left it still gets through, the more noise it stands"}]}

def _behave_in_child(domain, name, progress):
    """`previews.behavior`, run in a process of its own, so that a long build in it (a beacon's whole frame) can be given up on"""
    last, why = _run_child(_BEHAVE_DEFINITION, {"domain": domain, "name": name}, progress)
    if last and "error" in last:
        raise ValueError(last["error"])
    if not last or "preview" not in last:
        raise ValueError(_s.could_not_be_run(name=name, last=why or "it ended without saying why"))
    return last["preview"]

def behaved(ref, progress=None):
    """{"ref", "preview"}: the charts of what a definition does (previews.behavior; a profile's: its loopback at falling SNR), which run it,
    `progress(fraction, text)` saying how far. {"ref", "stopped"} where `progress` raised previews.Stopped"""
    domain, name = _checked(ref)
    progress = progress or previews.unwatched
    try:
        done = (_behave_profile(name, progress) if domain == "profile" else _behave_in_child(domain, name, progress) if domain in settings.profiles.BEHAVE_APART
                else previews.behavior(domain, name, progress))
    except previews.Stopped:
        return {"ref": str(ref), "stopped": True}
    if done is None:
        raise ValueError(_s.nothing_to_run_for(ref=ref))
    return {"ref": str(ref), "preview": done}

# ---- a frame, a signal, a profile of your own

def laid_out(message):
    """`rp.profile.layout` of a message as the page holds it (its to_dict)"""
    from ..profile import layout
    if not isinstance(message, dict):
        raise ValueError(_s.a_decoded_message())
    name = str(message.get("profile") or "")
    try:
        _checked(f"profile/{name}")
    except ValueError: # (a chain's: its parts, without fields)
        message = {**message, "profile": ""}
    return layout(message)

def near(msg):
    """`catalogue.explain` of a signal as the page measures it: {"baud", "bw", "cf"}, each a number or null"""
    from ..profile.catalogue import explain
    def number(key):
        v = msg.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None
    return explain(baud=number("baud"), bw=number("bw"), cf=number("cf"))

def created(parent, name, dest):
    """A profile of your own, `name` ("family/mode"), that extends profile `parent`: written into the config folder
    `dest`, which is searched from then on. -> {"name"}"""
    domain, base = _checked(parent)
    if domain != "profile":
        raise ValueError(_s.not_a_profile(parent=parent))
    name = str(name).strip()
    parts = name.split("/")
    if len(parts) != 2 or any(not p or not all(c.isalnum() or c in "_-" for c in p) for p in parts):
        raise ValueError(_s.a_name_is_family_mode_of(name=name))
    if name in profiles():
        raise ValueError(_s.is_there_already_give_it_another(name=name))
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if dest.resolve() not in [Path(r).resolve() for r in _config.roots()]:
        _config.add_config_path(dest)
    _config.new(f"profile/{name}", dest, extends=base)
    return {"name": name}
