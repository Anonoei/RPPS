"""What a profile needs and gives, before it runs: for a program building a menu (rpps.profile.Decoder uses it too)

Each profile's "requires" (config/profile, rpps.profile) says, as expressions over its params and `baud`:

    baud          its symbol rate (chips, subcarrier spacing), or null when the standard leaves it open (DVB-S, CCSDS):
                  given to the Decoder, or measured
    Fs            the sample rate it receives at
    bw            the bandwidth of the channel it takes
    min_bw        the narrowest a signal of it measures (optional: broadcast OFDM, which always fills its channel)
    sps           samples a symbol of its input, where the profile has no `sps` param (its choices differ)
    min_samples   enough samples for one message
    input         "baseband" (complex samples of the channel, default) or "audio" (an FM channel's audio: AX.25)
    from_cf       params that follow from the signal's center frequency `cf` (BLE's advertising channel, NR's fc)
    band          the radio bands it is used in, [[low, high], ...] [Hz] (optional: where what the signal is fixes them, as
                  DME's or GPS's; not where anyone may use a waveform anywhere)

    rp.profile.info("dvbs2/normal", baud=27.5e6).requires["Fs"]      # 110e6 at 4 samples a symbol
    [i.name for i in rp.profile.catalogue() if i.requires["Fs"] and i.requires["Fs"] <= 20e6]

They are written by hand: nothing works them out. A profile may leave any of them out, and rp.profile.Decoder then makes
do: without `Fs` the profile takes the samples at the rate the front end gives (about 3 x `bw`), without `bw` its channel
is `Fs` wide (all the samples hold, without either), without `min_samples` a good message counts as "locked" for the
Decoder's WINDOW_S and a search holds no length against the signal. A shipped profile says them all.

Any other key is a ConfigError (a misspelt one would otherwise read as "says nothing"), as is an `input` not listed or a
`from_cf` param the profile doesn't declare.

They narrow a search, too: what a signal was measured to be rules out the profiles it can't be, before any is built.
`fits` says why one can't (None when it may), `candidates` lists the variants (rp.profile.variants) that may:

    rp.profile.fits("ble/adv", baud=250e3)            # "its rate is 1e+06, not 250000"
    rp.profile.candidates(baud=27.5e6, bw=36e6)       # [("ccsds/tm_concat", {...}), ..., ("dvbs2/normal", {...}), ...]

    baud      the measured symbol rate: a profile whose rate is set takes it within `tol`; an open one takes any
    bw        the measured width: no wider than the profile's channel (`tol` over); narrower is fine (a burst, a pulse
              that doesn't fill it) down to min_bw, where the profile says one: no wide mode search on a narrow carrier
    Fs        the rate of the samples there are: they must hold the profile's channel (what rp.profile.Decoder needs)
    seconds   how long the samples there are last: at least a message's worth (min_samples). Worst case: a profile
              whose frames vary (DVB-S2's short frames) can decode from less, so a search that may see those leaves it out
    input     "baseband" or "audio"
    cf        the signal's carrier [Hz]: in one of the profile's bands (`rp.profile.settings.catalogue.BANDS` False: not
              held against them, for a recording whose center is a converter's output). 0 is a recording that doesn't say
A measure not given rules nothing out; neither does one a profile can't say (a width before its open rate is known).

What was measured also picks choices: a param that says "from" has the one choice `matched` gives for it:

    mod       the modulation: the same constellation definition
    rolloff   the pulse's roll-off: the nearest choice
    baud      the symbol rate, bw: the signal's width, cf: its carrier [Hz]: the nearest choice, within
              `settings.catalogue.TOL` of it
A choice is compared by its field of that name (else "constellation" for a mod, "pulse" for a rolloff), else by itself:
"8psk", 9600, "0p20", "rrc/0p20".

`channels` are the carriers a profile is always on [Hz] (BLE's three advertising channels, ADS-B's 1090 MHz), beside
`band`: `rp.profile.channels(cf, Fs)` lists those a capture holds, and `rpps monitor` tries each directly, without
waiting for a survey to box and identify a signal there.

A param that says `"reach": true` is a range of carrier offsets the profile searches (its sync signals are found by it):
a search that found no sync in the channel runs the profile again with it as wide as the channel leaves room about the
box (`settings.framed.REACH` at most), where the box's center is a fragment's.

A search also tries no branch twice. The params a profile's "detect" searches or learns are left to it (`variants`: one
candidate, not one a value), and a profile marked "identify": false, whose signals another finds itself (dvbt/native beside
dvbt/auto), isn't one of `candidates`' unless named; it loads by name as any does.
"""
import itertools
import math
import re

from pysdrlib import units

from .. import _cache, _config, _strings
from .._sentinel import SENTINEL
from ..errors import ConfigError
from . import settings
from .profile import ls

_s = _strings.of(__name__)

KEYS = ("baud", "Fs", "bw", "min_samples") # Every profile's requires has these, in this order (each may use those before)
OTHER = ("min_bw", "input", "fm", "from_cf", "sps", "band", "channels", "comment")
INPUTS = ("baseband", "audio")
FIELDS = {"mod": ("mod", "constellation"), "rolloff": ("rolloff", "pulse"), # What a param can be picked by ("from"),
          "baud": ("baud",), "bw": ("bw",), "cf": ("cf",)}                  # and the fields a choice says it in

class ProfileInfo:
    """A profile, described: name, comment, ref, tags, link ({field: [values]}: rp.linked), params ({name: {"default", "comment", and "choices" when it has them}}), requires (evaluated:
    baud, Fs, bw, min_samples, None where they wait for a baud not given; input; from_cf as written; comment), kinds (the
    message kinds it gives, sorted: what `Profile.rx(kinds=...)` and the Decoder take; the profile is built, with the params
    given, when first asked)"""
    __slots__ = ("name", "comment", "ref", "tags", "link", "params", "requires", "_given", "_kinds")
    FIELDS = ("name", "comment", "ref", "tags", "link", "params", "requires", "kinds")

    def __init__(self, name, comment, ref, tags, link, params, requires, given=None):
        self.name, self.comment, self.ref, self.tags, self.link = name, comment, ref, tags, link
        self.params, self.requires = params, requires
        self._given, self._kinds = dict(given or {}), None

    @property
    def kinds(self):
        if self._kinds is None:
            from .profile import load
            self._kinds = sorted(load(self.name, **self._given).kinds())
        return self._kinds

    def to_dict(self):
        return {k: getattr(self, k) for k in self.FIELDS}

    def __repr__(self):
        r = self.requires
        rate = "any rate" if r["Fs"] is None else f"{units.format(r['Fs'], 'S/s')}"
        return f"<ProfileInfo {self.name}: {rate}, {r['input']}>"

def requirements(req, values, baud=None, name="profile"):
    """A profile's "requires", evaluated over its param values (and `baud`, for a profile whose rate is open). A profile of
    your own without one says nothing: every value None"""
    unknown = set(req) - set(KEYS) - set(OTHER)
    if unknown:
        raise ConfigError(_s.requires_has_no_takes(name=name, sorted_unknown=sorted(unknown), list_keys_other=list(KEYS + OTHER)))
    if req.get("input", "baseband") not in INPUTS:
        raise ConfigError(_s.requires_input_not_one_of(name=name, req_input=req['input'], list_inputs=list(INPUTS)))
    band = req.get("band")
    if band is not None and not (isinstance(band, list) and all(isinstance(b, list) and len(b) == 2 and b[0] < b[1] for b in band)):
        raise ConfigError(_s.requires_band_is_low_high_in(name=name, band=band))
    out = {"input": req.get("input", "baseband"), "from_cf": dict(req.get("from_cf") or {}), "comment": req.get("comment"),
           "band": None if band is None else [[float(a), float(b)] for a, b in band]}
    at = req.get("channels")
    if at is not None and not (isinstance(at, list) and all(isinstance(f, (int, float)) and f > 0 for f in at)):
        raise ConfigError(_s.requires_channels_is_carrier_in_hz(name=name, at=at))
    out["channels"] = None if at is None else [float(f) for f in at]
    v = dict(values)
    for k in KEYS:
        e = req.get(k)
        if k == "baud" and baud is not None:
            if e is not None and not math.isclose(float(_config.evaluate(e, v, f"{name} requires")), float(baud), rel_tol=1e-3):
                raise ValueError(_s.its_rate_is_set_not(name=name, e=e, baud=baud))
            val = float(baud)
        elif e is None:
            val = None
        else:
            try:
                val = _config.evaluate(e, v, f"{name} requires") if isinstance(e, str) else e
            except TypeError: # Waits for a baud not given
                val = None
        if k == "min_samples" and val is not None:
            val = int(math.ceil(val))
        elif val is not None:
            val = float(val)
        out[k] = val
        v[k] = val
    e = req.get("sps") # (samples a symbol of the input, for a profile with no "sps" param)
    out["sps"] = None if e is None else float(_config.evaluate(e, v, f"{name} requires") if isinstance(e, str) else e)
    try:
        e = req.get("min_bw")
        e = _config.evaluate(e, v, f"{name} requires") if isinstance(e, str) else e
        out["min_bw"] = None if e is None else float(e)
    except TypeError: # Waits for a baud not given
        out["min_bw"] = None
    e = req.get("fm") # (a profile that takes an FM channel's audio: the deviation an Encoder sends that audio with, 0 for none)
    out["fm"] = float((_config.evaluate(e, v, f"{name} requires") if isinstance(e, str) else e) or 0)
    return out

def _definition(name):
    """Profile `name` as its file reads (its "extends" applied, its params not filled in): not to be changed, as a search
    keeps it (it asks for every signal, and each read is a copy)"""
    from ..code.coding import search_memo
    memo = search_memo()
    key = ("profile definition", name, _config.state())
    if memo is not None and key in memo:
        return memo[key]
    file = _config.find("profile", name)
    if file is None:
        raise FileNotFoundError(_s.profile_not_found(name=name, config_hint_profile=_config.hint('profile', name, _config.ls('profile'))))
    obj = _config.read(file)
    if memo is not None:
        memo[key] = obj
    return obj

def info(name, baud=None, **params):
    """A profile described (ProfileInfo), its requires evaluated with these params (the defaults otherwise) and `baud`.
    Within a search (rp.code.sharing) it is worked out once for a profile, baud and params, and shared: not to be changed"""
    from ..code.coding import search_memo
    memo = search_memo()
    key = ("profile info", name, baud, repr(sorted(params.items())), _config.state())
    if memo is None: # (outside a search: kept for the next one, until the definitions change)
        return _info_kept(key, name, baud, tuple(params.items()))
    if key not in memo:
        memo[key] = _info_kept(key, name, baud, tuple(params.items()))
    return memo[key]

def _info_kept(key, name, baud, params):
    try:
        return _kept(key, name, baud, params)
    except TypeError: # (a param that cannot be hashed: not kept)
        return _info(name, baud, **dict(params))

@_cache.cached("SMALL")
def _kept(key, name, baud, params):
    return _info(name, baud, **dict(params))

def _info(name, baud=None, **params):
    obj = _definition(name)
    decl = obj.get("params") or {}
    unknown = set(params) - set(decl)
    if unknown:
        raise ConfigError(_s.profile_no_params_has(name=name, sorted_unknown=sorted(unknown), sorted_decl=sorted(decl)))
    check_from(obj, f"profile/{name}")
    values = {**_config.declared(obj), **params}
    _config.typed(obj, values, f"profile/{name}")
    values = _config.chosen(obj, values, f"profile/{name}")
    req = obj.get("requires") or {}
    stray = set(req.get("from_cf") or {}) - set(decl)
    if stray:
        raise ConfigError(_s.profile_requires_from_cf_sets_not(name=name, sorted_stray=sorted(stray), sorted_decl=sorted(decl)))
    ps = {k: {"default": v.get("default") if isinstance(v, dict) else v,
              "comment": v.get("comment") if isinstance(v, dict) else None,
              **({"choices": list(v["choices"])} if isinstance(v, dict) and "choices" in v else {})} for k, v in decl.items()}
    return ProfileInfo(name, obj.get("comment", ""), obj.get("ref"), list(obj.get("tags") or []),
                       _config.check_link(obj.get("link"), f"profile/{name}"), ps,
                       requirements(req, values, baud, f"profile/{name}"), params)

def _requires(name, baud=None, **params):
    """`info(...).requires`: it holds every profile against every signal. Not to be changed"""
    return info(name, baud, **params).requires

def fits(name, baud=None, bw=None, Fs=None, seconds=None, input=None, tol=SENTINEL, cf=None, **params):
    """Why a signal measured so can't be profile `name` (with these params): a str, or None when it may be (see module)"""
    if tol is SENTINEL:
        tol = settings.catalogue.TOL
    r = _requires(name, **params)
    if input is not None and input != r["input"]:
        return f"it takes {r['input']}, not {input}"
    if cf and r["band"] is not None and settings.catalogue.BANDS and not any(a <= float(cf) <= b for a, b in r["band"]):
        return f"it is used in {', '.join(f'{a/1e6:g}-{b/1e6:g} MHz' for a, b in r['band'])}, not at {float(cf)/1e6:g} MHz"
    if baud is not None:
        if r["baud"] is not None:
            if not math.isclose(r["baud"], float(baud), rel_tol=tol):
                return f"its rate is {r['baud']:g}, not {float(baud):g}"
        else: # An open rate: what it needs at this one
            r = _requires(name, baud=baud, **params)
    if bw is not None and r["bw"] is not None and float(bw) > r["bw"]*(1 + tol):
        return f"its channel is {r['bw']:g} Hz wide, not {float(bw):g}"
    if bw is not None and r["min_bw"] is not None and float(bw) < r["min_bw"]:
        return f"it measures at least {r['min_bw']:g} Hz wide, not {float(bw):g}"
    if Fs is not None and r["bw"] is not None and float(Fs) < r["bw"]:
        return f"it needs {r['bw']:g} Hz of channel, samples at {float(Fs):g} hold less"
    if seconds is not None and r["Fs"] is not None and r["min_samples"] is not None and float(seconds)*r["Fs"] < r["min_samples"]:
        return f"a message takes {r['min_samples']/r['Fs']:g} s, there are {float(seconds):g}"
    return None

def candidates(names=None, baud=None, bw=None, Fs=None, seconds=None, input=None, tol=SENTINEL, limit=64, measured=None):
    """[(name, params)]: each variant (rp.profile.variants) of each profile (`names`, or every blind one but those
    marked "identify": false) a signal measured so may be (`fits`), in name order, the defaults of each first. `baud` and
    `bw` also pick the params that say so, beside what `measured` gives (`matched`)"""
    if tol is SENTINEL:
        tol = settings.catalogue.TOL
    measured = {"baud": baud, "bw": bw, **(measured or {})}
    return [(n, v) for n in (_names() if names is None else names) for v in variants(n, limit, measured=measured)
            if fits(n, baud=baud, bw=bw, Fs=Fs, seconds=seconds, input=input, tol=tol, cf=measured.get("cf"), **v) is None
            and _emits(n, measured)]

def _emits(name, measured):
    """Whether profile `name`'s link allows a signal seen so (measured "duty", and "seen" seconds): one always on is not seen in bursts,
    one that is always in bursts is not seen steady for longer than a burst may last"""
    duty = measured.get("duty")
    if duty is None or not settings.catalogue.EMISSION:
        return True
    s = settings.catalogue
    if duty < s.BURSTY:
        return _emission(name) != {"continuous"}
    if duty >= s.STEADY and (measured.get("seen") or 0.0) >= s.STEADY_SECONDS:
        return _emission(name) != {"burst"}
    return True

def _emission(name):
    """How profile `name`'s link is on (a set of "continuous", "burst", "either"; empty: it says none)"""
    return _config.link_properties(info(name).link, "access", "emission")

def explain(baud=None, bw=None, cf=None, names=None, limit=SENTINEL):
    """Which profiles a signal measured so may be, and why it is not the nearest of the others: {"fits": [names], "near":
    [(name, why)]}. `fits` and the reasons are `fits`'s, with each profile's default params; the `limit` nearest of the
    rest are given: those used at `cf` first, then by how far their rate (or bandwidth) is from the measured one"""
    if limit is SENTINEL:
        limit = settings.catalogue.NEAR
    ok, near = [], []
    for name in (_names() if names is None else names):
        try:
            why, r = fits(name, baud=baud, bw=bw, cf=cf), info(name).requires
        except Exception: # (one that does not read is not tried)
            continue
        if why is None:
            ok.append(name)
            continue
        here = bool(cf) and r["band"] is not None and any(a <= float(cf) <= b for a, b in r["band"])
        far = min((abs(math.log(float(m)/r[k])) for k, m in (("baud", baud), ("bw", bw)) if m and r[k]), default=math.inf)
        near.append(((not here, far, name), name, why))
    return {"fits": ok, "near": [(name, why) for _, name, why in sorted(near)[:limit]]}

def channels(cf, Fs, names=None):
    """[(name, offset, bandwidth)], in Hz: the fixed carriers ("requires" channels) of profiles `names` (default: those a
    search tries) whose channel a capture at `cf` of `Fs` samples a second holds whole; none where `cf` is 0 (not said)"""
    out = []
    for name in (_names() if names is None else names) if cf else ():
        try:
            r = info(name).requires
        except Exception: # (one that doesn't read is not tried)
            continue
        out += [(name, f - cf, r["bw"]) for f in r["channels"] or () if r["bw"] and abs(f - cf) + r["bw"]/2 <= Fs/2]
    return out

def unreachable(name):
    """Why a blind search (rp.analysis.identify.signals) can never name profile `name`: a str, or None when it may. A search
    names a profile by its codes, found on the symbols; by running it where it finds its own frames by a header's
    preamble; or by running it at its own rate, when "requires" fixes baud, Fs and bw. Only what the definition makes
    certain is said: one run either way is still named only when a check of its own passes"""
    obj = _definition(name)
    if obj.get("identify") is False:
        return 'it says "identify": false'
    def flat(steps):
        for s in steps:
            yield s
            for b in (s.get("branches") or {}).values():
                yield from flat(b.get("steps", []) if isinstance(b, dict) else b if isinstance(b, list) else [])
    steps = list(flat(obj.get("steps") or []))
    if any(s.get("code") == "fec" or (s.get("sync") == "find_word" and s.get("header")) for s in steps):
        return None
    r = info(name).requires
    if all(r[k] is not None for k in ("baud", "Fs", "bw")):
        return None
    return 'it has no code to know it by, no frame header to find, and "requires" leaves its rate open'

def rolloffs(names=None):
    """The roll-offs the params "from": "rolloff" choose among, sorted, of profiles `names` (default: those a search
    tries): what to fit a pulse by (rpps.sync.rolloff)"""
    from ..code.coding import search_memo
    memo = search_memo() if names is None else None # (a search asks for every signal: worked out once)
    key = ("rolloffs", _config.state())
    if memo is not None and key in memo:
        return list(memo[key])
    out = set()
    for n in _names() if names is None else names:
        try:
            decl = _definition(n).get("params") or {}
        except Exception:
            if names is not None:
                raise
            continue
        for spec in decl.values():
            if isinstance(spec, dict) and spec.get("from") == "rolloff" and spec.get("choices"):
                out |= {x for _, v in _compared(spec) if (x := _number(v)) is not None}
    if memo is not None:
        memo[key] = sorted(out)
    return sorted(out)

def _names():
    """The profiles a search tries: every blind one (no made-up ones; the selected tags) but those marked "identify": false"""
    names = [f"{family}/{mode}" for family, modes in sorted(ls(blind=True).items()) for mode in modes]
    return [n for n in names if _searched(n)]

def _searched(name):
    """Whether a search tries a profile: not one marked "identify": false (another that detects its choices covers it)"""
    try:
        return _definition(name).get("identify", True)
    except Exception: # (one that doesn't read is the candidates' to pass over)
        return True

def lineage(name):
    """The profiles `name` extends, nearest first (its file's "extends", as written): [] for one that extends none. Of two
    profiles that read a signal alike, the one fewer levels down is the more general name"""
    out = []
    while name and len(out) < 16:
        try:
            parent = _config._head(_config.find("profile", name)).get("extends")
        except Exception:
            break
        if not parent or parent in out: # (a cycle is the config's error: not followed)
            break
        out.append(parent)
        name = parent
    return out

def variants(name, limit=64, detected=False, measured=None):
    """The param values a blind search tries for a profile: every combination of the choices of its params (but those
    marked "identify": false, and those its "detect" searches or learns itself: left unset, the profile finds them), the
    defaults first, at most `limit` of them; [{}] for a profile with none to try. A variant is `load(name, **v)`.
    detected: with the params it detects too, as `check` loads every one. measured: what the signal was measured to be
    (`matched`): a param it picks has that one value, even one marked "identify": false"""
    obj = _definition(name)
    check_from(obj, f"profile/{name}")
    decl, found = obj.get("params") or {}, set()
    if not detected and (spec := obj.get("detect")):
        learn = spec.get("learn") or []
        found = {*(spec.get("params") or ()), *(spec.get("try") or ()),
                 *(p for rule in ([learn] if isinstance(learn, dict) else learn) for p in rule.get("params") or ())}
    picked = {k: v for k, v in _matched(decl, measured or {}).items() if k not in found}
    axes = [k for k, spec in decl.items() if isinstance(spec, dict) and spec.get("choices")
            and spec.get("identify", True) and k not in found and k not in picked]
    return [{**v, **picked} for v in combinations(decl, axes, limit)]

def matched(name, measured):
    """{param: choice}: the params of profile `name` that what was measured picks (see module). measured: {"mod": a
    constellation's name, "rolloff", "baud", "bw", "cf": numbers}, any of them, None for one not measured. A param
    nothing matches isn't in the result"""
    obj = _definition(name)
    check_from(obj, f"profile/{name}")
    return _matched(obj.get("params") or {}, measured)

def searched(name):
    """The params a profile's "detect" finds on the samples (so nothing measured picks them)"""
    return set((_config.read(_config.find("profile", name)).get("detect") or {}).get("params") or ())

def picked(name):
    """{param: measurement}: the params of profile `name` a measurement picks (those that say "from")"""
    decl = _definition(name).get("params") or {}
    return {k: v["from"] for k, v in decl.items() if isinstance(v, dict) and "from" in v}

def definition(constellation):
    """What to compare constellation names by: the definition's file ("8psk" is "psk/8psk"), else the name, lower case"""
    name = str(constellation).lower()
    return _config.find("constellation", name) or name

def _compared(spec):
    """[(choice, what a measurement is compared with)] of a param's choices"""
    choices, fields = spec["choices"], FIELDS[spec["from"]]
    if not isinstance(choices, dict):
        return [(c, c) for c in choices]
    return [(c, next((v[f] for f in fields if f in (v or {})), c)) for c, v in choices.items()]

def _number(v):
    """The number a choice says: 9600, "9600", "0p20" or "rrc/0p20" (0.2); None for none"""
    if isinstance(v, bool):
        return None
    try:
        return float(re.sub(r"(?<=\d)p(?=\d)", ".", str(v).rsplit("/", 1)[-1]))
    except ValueError:
        return None

def _matched(decl, measured):
    out = {}
    for k, spec in decl.items():
        if not isinstance(spec, dict) or "from" not in spec or (x := measured.get(spec["from"])) is None:
            continue
        pairs = _compared(spec)
        if spec["from"] == "mod":
            hit = next((c for c, v in pairs if definition(v) == definition(x)), None)
        else:
            hit, value = min(((c, _number(v)) for c, v in pairs), key=lambda cv: abs(cv[1] - x))
            if spec["from"] != "rolloff" and abs(value - x) > settings.catalogue.TOL*abs(value):
                hit = None
        if hit is not None:
            out[k] = hit
    return out

def check_from(obj, where):
    """A ConfigError for a param's "from" that could never pick: an unknown measurement, no "choices", or a choice with
    no number to compare a measured one with"""
    for k, spec in (obj.get("params") or {}).items():
        if not isinstance(spec, dict) or "from" not in spec:
            continue
        what = spec["from"]
        if what not in FIELDS:
            raise ConfigError(_s.one_of(what=f'{where}: param {k}: "from"', choices=list(FIELDS), got=what))
        if not spec.get("choices"):
            raise ConfigError(_s.param_from_picks_one_of_its(where=where, k=k))
        if what != "mod" and (bad := [c for c, v in _compared(spec) if _number(v) is None]):
            raise ConfigError(_s.param_from_the_choices_give_no(where=where, k=k, bad=bad, what=what))

def combinations(decl, params, limit=64):
    """Every combination of the "choices" of `params` (of a definition's declared params, `decl`), each param's default
    first, at most `limit` of them; [{}] for no params"""
    axes = []
    for k in params:
        keys = list(decl[k]["choices"])
        default = decl[k].get("default")
        first = next((c for c in keys if c == default or (isinstance(c, str) and c == str(default))), None)
        vals = [default] if first is not None else []
        axes.append(vals + [c for c in keys if c is not first])
    return [dict(zip(params, combo)) for combo in itertools.islice(itertools.product(*axes), limit)]

def catalogue():
    """Every profile there is, described (with its defaults), by name"""
    return [info(f"{family}/{mode}") for family, modes in sorted(ls().items()) for mode in modes]
