"""Steps that stand for other steps, written out when a profile's parameters are filled in (rpps._config.resolve): what
builds, runs and transmits a profile sees only the steps they give

**Another profile's steps.** A deframer that reads decoded bits, after the profile that decodes them:

    "steps": [..., {"code": "fec", "name": "product/x"},
              {"profile": "my/frame/e1", "id": "e1", "args": {"slot": {"param": "slot"}}}]

The named profile's steps stand there, loaded with "args" (values for its params), and its "controls" join this profile's. An id of its steps
that this profile uses too becomes "<id>.<its id>" ("id" here: the profile's last name part when left out), in its controls
and "anchor"s as well. Its other keys ("requires", "loopback", "tags") are about it alone, and are left.

**A framed block of symbols.** A sync word every `length` symbols, said once:

    {"framed": {"constellation": "qpsk", "word": 4175250008, "bits": 32, "length": 8160, "threshold": 0.93, "errors": 3},
     "id": "uw"}

It is these steps: the frame sync on the symbols ("<id>"), the constellation ("<id>.map"), the word found again in the
bits with what follows it cut to the frame ("<id>.delimit"), and the word taken off ("<id>.marker"), so the next step reads
`length` symbols' bits less the word's. Its keys:

| Key | Says |
|---|---|
| `constellation`, `mapping` | the points (and labelling) the whole frame is read with |
| `word`, `bits` | the word as bits: an integer, first bit sent the most significant, and how many |
| `symbols` | or the word as the labels of the symbols it is sent as: a list of integers, a label each |
| `length` | symbols a frame, the word's included |
| `threshold`, `errors` | the correlation the frame sync needs, and the bit errors the word may have |
| `unaligned` | true: the word may start on any bit of a symbol (a frame structure laid over bits). `"<id>.edges"` is added |
| `frame` | further keys of the frame sync ("cfo", "scale", ...) |
"""
import contextvars

from .. import _config
from .._config.definitions import step_id as _id
from ..errors import ConfigError
from .. import _strings
_s = _strings.of(__name__)

_FRAMED = {"constellation", "mapping", "word", "bits", "symbols", "length", "threshold", "errors", "unaligned", "frame",
           "comment"}
_REFERS = ("anchor",) # a step's keys that name another step
_LOADING = contextvars.ContextVar("rpps_profile_including", default=()) # the profiles being included, outermost first


def expanded(obj, name):
    """`obj` (resolved) with its "profile" and "framed" steps written out, and the included profiles' controls merged in"""
    out, controls = [], dict(obj.get("controls") or {})
    own = {_id(s) for s in obj["steps"] if "profile" not in s}
    for step in obj["steps"]:
        if "framed" in step:
            out += _framed(step, name)
        elif "profile" in step:
            steps, more = _included(step, name, own | {_id(s) for s in out})
            out += steps
            controls.update(more)
        else:
            out.append(step)
    return {**obj, "steps": out, **({"controls": controls} if controls else {})}


def _included(step, name, taken):
    ref = step["profile"]
    where = f"{name}: step {{\"profile\": {ref!r}}}"
    if extra := sorted(set(step) - {"profile", "id", "args", "comment"}):
        raise ConfigError(_s.takes_id_and_args_not(where=where, extra=extra))
    loading = _LOADING.get()
    if ref in loading:
        raise ConfigError(_s.profiles_include_each_other(where=where, join_loading_ref=' -> '.join((*loading, ref))))
    file = _config.find("profile", ref)
    if file is None:
        raise ConfigError(_s.no_such_profile(where=where, config_hint_profile=_config.hint('profile', ref, _config.ls('profile'))))
    token = _LOADING.set((*loading, ref))
    try: # (resolving it writes out what it includes in turn)
        inner = _config.resolve(_config.read(file), step.get("args"), f"profile/{ref}")
    finally:
        _LOADING.reset(token)
    if set(inner.get("defaults") or ()) - {"map"}:
        raise ConfigError(_s.it_has_sync_defaults_which_would(where=where))
    prefix = step.get("id", ref.split("/")[-1])
    from .steps._core import mapped
    steps = [dict(mapped(s, inner.get("defaults"))) for s in inner["steps"]]
    controls = inner.get("controls") or {}
    ids = {_id(s) for s in steps}
    renamed = {i: f"{prefix}.{i}" for i in ids if i in taken}
    if renamed:
        for s in steps:
            if _id(s) in renamed:
                s["id"] = renamed[_id(s)]
            for k in _REFERS:
                if s.get(k) in renamed:
                    s[k] = renamed[s[k]]
    def entry(e):
        if not isinstance(e, dict) or not isinstance(e.get("drive"), dict):
            return e
        return {**e, "drive": {renamed.get(k, k): v for k, v in e["drive"].items()}}
    return steps, {renamed.get(k, k): entry(e) for k, e in controls.items()}


def _framed(step, name):
    from .. import symbol
    spec = step["framed"]
    sid = step.get("id", "framed")
    where = f"{name}: step {sid!r} (framed)"
    if extra := sorted(set(step) - {"framed", "id", "comment"}):
        raise ConfigError(_s.its_keys_go_inside_framed_not(where=where, extra=extra))
    if extra := sorted(set(spec) - _FRAMED):
        raise ConfigError(_s.no_key_it_takes(where=where, extra=extra[0], config_suggest_extra=_config.suggest(extra[0], _FRAMED), sorted_framed=sorted(_FRAMED)))
    for k in ("constellation", "length"):
        if k not in spec:
            raise ConfigError(_s.needs(where=where, k=k))
    bps = len(symbol.load(spec["constellation"], spec.get("mapping")).points).bit_length() - 1
    if ("symbols" in spec) == ("word" in spec or "bits" in spec):
        raise ConfigError(_s.the_word_is_either_word_or(where=where))
    if "symbols" in spec:
        labels = [int(v) for v in spec["symbols"]]
        if bad := [v for v in labels if not 0 <= v < 1 << bps]:
            raise ConfigError(_s.has_labels_0_to_not(where=where, spec_constellation=spec['constellation'], bps=(1 << bps) - 1, bad=bad[0]))
        word, bits = 0, len(labels)*bps
        for v in labels:
            word = word << bps | v
    else:
        from .steps._core import _word
        word, bits, _ = _word(spec, where)
        if bits is None:
            raise ConfigError(_s.the_word_is_given_inline_0x(where=where))
        word, bits = int(word, 0) if isinstance(word, str) else int(word), int(bits)
        if word < 0 or word >> bits:
            raise ConfigError(_s.the_word_does_not_fit_in(where=where, word=word, bits=bits))
    length = int(spec["length"])
    after = length*bps - bits
    if after <= 0:
        raise ConfigError(_s.a_frame_of_symbols_is_bits(where=where, length=length, length_bps=length * bps, bits=bits))
    unaligned = bool(spec.get("unaligned"))
    if unaligned and bps < 2:
        raise ConfigError(_s.a_symbol_of_is_one_bit(where=where, spec_constellation=spec['constellation']))
    w = {"word": word, "bits": bits}
    sync = {"sync": "find_word", "id": sid, "length": length, **w, **(spec.get("frame") or {})}
    if "threshold" in spec:
        sync["threshold"] = spec["threshold"]
    mapped = {"symbol": "constellation", "id": f"{sid}.map", "name": spec["constellation"]}
    if "mapping" in spec:
        mapped["mapping"] = spec["mapping"]
    out = [sync, mapped]
    if unaligned: # (a bit ahead of the first frame and the word after the last: the delimiter finds it on either bit)
        sync["before"] = 1
        sync["unaligned"] = bps
        out.append({"code": "insert", "id": f"{sid}.edges", "lead": {"word": 0, "bits": bps - 1},
                    "tail": {"word": word << bps - 1, "bits": bits + bps - 1}})
    delimit = {"sync": "find_word", "id": f"{sid}.delimit", "length": after, **w}
    if "errors" in spec:
        delimit["errors"] = spec["errors"]
    out += [delimit]
    return out


_config.params.register_composer(expanded)
