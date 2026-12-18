"""A profile's layers in one line, outermost first, for people: what a match is, beside its name

    rp.profile.summary("dvbs/qpsk")
    # RRC_0.35:QPSK_R090_CONJ:CONV_K7_1/2:INT_FORNEY_12.17:RS_204.188:SCR_DVB
    rp.profile.summary("dvbs/qpsk", inverted_spectrum=True)
    # RRC_0.35:QPSK_R090_CONJ:Inverted:CONV_K7_1/2:...

Pulse, modulation (with its bit map's rotation and conjugation, if any: QPSK_R090_CONJ),
"Inverted" for a spectrum found turned over, then the line codes, scramblers, interleavers, codes,
CRCs and framing in receive order. A code is its family and its rate (CONV_K7_3/4) or its n.k (RS_204.188), codes that
make one together are joined by + (GOLAY_23.12+RS_72.62). A step whose definition each frame names (DVB-S2's MODCOD) is
its family alone (LDPC), its modulation ACM; branches that differ are {a|b}. It is read, not parsed: the wording may
change
"""
import json
import re
from pathlib import Path

from .. import _config
from ..errors import ConfigError

PULSES = {"gaussian": "GAUSS"}
CPM = {"gmsk/gsm": "GMSK", "soqpsk/irig106": "SOQPSK-TG", "soqpsk/milstd188181": "SOQPSK", "multih/artm": "ARTM-CPM",
       "fsk/pcmfm": "PCM-FM"}
KEYINGS = {"tones/ft8": "8FSK", "tones/jt65": "65FSK", "tones/wspr": "4FSK", "barker11": "DSSS",
           "ieee802154_2450": "DSSS", "ieee802154_oqpsk16": "DSSS"}
SPREADS = {"barker11", "ieee802154_bpsk15"} # Sequences that make a signal direct-sequence spread
LINES = {"nrzm": "NRZ-M", "biphase_s": "BIPHASE-S", "thomas": "MANCHESTER-THOMAS", "prefix": "PULSE-CODED"}
SCRAMBLERS = {"v35": "v.35", "v35_itu": "v.35", "g3ruh": "G3RUH", "dvb_energy": "SCR_DVB", "isdbt_energy": "SCR_ISDB-T",
              "drm_energy": "SCR_DRM", "dvbs2_bb": "SCR_DVB-S2-BB", "dvbs2_pl": "SCR_DVB-S2-PL", "ble_whiten": "SCR_BLE",
              "ieee80211a_ofdm": "SCR_802.11A", "ieee80211b": "SCR_802.11B", "ieee80211b_short": "SCR_802.11B"}
ROTATIONS = {"msk_turn_high", "msk_turn_low"} # Scramble steps that only turn a modulation's phase: no layer
ORDERS = {"lsb_first": "LSB-FIRST"} # Interleaver definitions that are a bit order
CODEBOOKS = {"wmbus_3of6": "3OF6", "link16_ccsk": "CCSK"}
RATED = {"conv", "ldpc", "turbo", "polar", "trellis", "rcpc"} # Families a definition names by their rate, not (n, k)
TOGETHER = {"concat", "chain"} # Code types that are their parts

def _definition(domain, name):
    """The definition, what it extends under it; None where there is none to read (no file, an abstract one)"""
    try:
        path = _config.find(domain, name)
        return None if path is None else _config.read(path)
    except (ConfigError, ValueError, KeyError, OSError):
        return None

def _code_definition(name):
    for folder in ("block", "conv", "words"):
        for full in (name, f"{folder}/{name}"):
            if (d := _definition("fec", full)) is not None:
                return d
    return None

def _numbers(base):
    return [w for w in base.split("_") if w.isdigit()]

def _int(v):
    return isinstance(v, int) and not isinstance(v, bool)

def _pulse(name):
    folder, _, base = str(name).partition("/")
    if folder == "rect" or base.startswith("msk"): # (no shaping to speak of; an MSK pulse is said as the modulation)
        return None
    family = PULSES.get(folder, folder.upper())
    value = re.search(r"(\d+)p(\d+)", base)
    return f"{family}_{value[1]}.{value[2]}" if value else family

def modulation(name, differential=False):
    """A constellation's name as people write it: "qam/dvbt_16qam_alpha1" -> "16QAM" """
    base = str(name).split("/")[-1].lower()
    level = re.fullmatch(r"(\d+)level.*", base)
    rings = re.search(r"(\d+(?:_\d+)+)(?:rb)?apsk", base)
    sized = re.search(r"(\d+)(apsk|qam|psk|ask)", base)
    if "pi4" in base and "qpsk" in base:
        out = "PI/4-QPSK"
    elif (plain := re.search(r"(?:^|_)(b|q)psk", base)):
        out = f"{plain[1].upper()}PSK"
    elif level:
        out = f"{level[1]}ASK"
    elif rings:
        out = f"{sum(map(int, rings[1].split('_')))}APSK"
    elif sized:
        out = f"{sized[1]}{sized[2].upper()}"
    else:
        out = base.upper()
    return f"D{out}" if differential and out.endswith("PSK") and "/" not in out else out

def _mapping(spec):
    """What a constellation step's map adds to the modulation's name: its rotation, and whether it is conjugated (which
    undoes a spectral inversion). "_R090_CONJ", "" for neither"""
    if spec.get("mapping") is None:
        return ""
    from .steps import constellation
    try:
        c = constellation(spec)
        m = c.mapping
        if isinstance(spec["mapping"], list): # (given as labels: the named map they are, if any)
            m = next(n for n in c.maps if list(n.arr) == list(m.arr))
    except Exception: # (a map each frame names, or one not defined here: the line goes without it)
        return ""
    turn, conjugated = "", False
    for word in re.sub(r"\(.*?\)", "", m.comment.split(":")[0]).split():
        if re.fullmatch(r"R\d{3}", word):
            turn = "" if word == "R000" else word
        elif word == "Inverted":
            conjugated = len(m.arr) > 2 # (two points conjugated are themselves)
    return "".join(f"_{w}" for w in (turn, "CONJ" if conjugated else "") if w)

def _conv(d, parts):
    rate = _numbers(parts[-1])[-2:] if len(parts) > 1 else []
    family = f"CONV_K{d['constraint']}" if _int(d.get("constraint")) else "CONV"
    if parts[0].endswith("rcpc"):
        family = "RCPC"
    if len(rate) == 2 and int(rate[0]) < int(rate[1]):
        return family, f"{rate[0]}/{rate[1]}"
    generators = d.get("generator")
    if d.get("puncture") is None and isinstance(generators, list) and len(generators) > 1:
        return family, f"1/{len(generators)}"
    return family, None

def _size(d, family, base):
    """A code's size as it is said: its rate, or n.k from the definition, else from its name; None"""
    nums = _numbers(base)[-2:]
    if family.lower() in RATED and len(nums) == 2 and int(nums[0]) < int(nums[1]) <= 64:
        return f"{nums[0]}/{nums[1]}"
    n, k = (d or {}).get("n"), (d or {}).get("k")
    if _int(n) and _int(k):
        cut = d.get("shorten") if _int(d.get("shorten")) else 0
        return f"{n + (d.get('extend') is True) - cut}.{k - cut}"
    if family.lower() not in RATED and len(nums) == 2 and int(nums[0]) > int(nums[1]):
        return f"{nums[0]}.{nums[1]}"
    return None

def code(name, bare=False):
    """A code definition as family and size: "rs/204_188" -> "RS_204.188", "k7_171_133/1_2" -> "CONV_K7_1/2",
    "bch/pocsag" -> "BCH_32.21". bare: the family alone"""
    name = str(name)
    for folder in ("block/", "conv/"):
        name = name.removeprefix(folder)
    parts = name.split("/")
    folder, base = parts[0], parts[-1]
    d = _code_definition(name) or {}
    kind = d.get("type")
    if d.get("base") == "words":
        return "PARITY"
    if d.get("base") == "conv" or re.match(r"k\d+_", folder):
        if not _int(d.get("constraint")) and (k := re.match(r"k(\d+)((?:_\d+)*)$", folder)):
            d = {"constraint": int(k[1]), "generator": k[2].split("_")[1:], **d}
        family, size = _conv(d, parts)
    elif kind in ("uep", "sequential"): # (convolutional codes, punctured by part or searched)
        return f"CONV_K{d['constraint']}" if _int(d.get("constraint")) else "CONV"
    elif kind in TOGETHER:
        inside = [code(p["code"], bare) for p in d.get("parts", ()) if isinstance(p, dict) and isinstance(p.get("code"), str)]
        return "+".join(dict.fromkeys(inside)) or folder.upper()
    elif kind == "segmented":
        inner = d.get("code")
        if isinstance(inner, str):
            return code(inner, bare=True)
        found = re.search(r"ldpc|bch|turbo|polar", json.dumps(inner))
        return found[0].upper() if found else "SEGMENTED"
    elif kind == "codebook":
        return CODEBOOKS.get(base, "CODEBOOK")
    elif kind == "repeat":
        return f"REPEAT_{d['count']}" if _int(d.get("count")) else "REPEAT"
    elif kind == "product" or folder == "product":
        if "tpc" in base and len(nums := _numbers(base)) >= 2:
            return "TPC" if bare else f"TPC_{nums[0]}.{nums[1]}"
        axes = [_numbers(str(d.get(a)).split("/")[-1])[-2:] for a in ("rows", "cols")]
        if not bare and all(len(a) == 2 for a in axes):
            return "PRODUCT_" + "x".join(".".join(a) for a in axes)
        return "PRODUCT"
    else:
        family = folder.split("_")[0].upper()
        size = _size(d, family, base)
    return family if bare or size is None else f"{family}_{size}"

def interleaver(spec, bare=False):
    """An interleave step as its kind and size: INT_FORNEY_12.17, INT_BLOCK_196, INT_I5 (depth 5)"""
    name = spec.get("name")
    if not isinstance(name, str):
        return "INT"
    folder, _, base = name.rpartition("/")
    if base in ORDERS:
        return ORDERS[base]
    d = _definition("interleave", name) or _definition("fec", f"interleave/{name}") or {}
    kind = d.get("type") or folder
    args = spec.get("args") or {}
    if kind == "forney":
        if _int(d.get("I")) and _int(d.get("M")):
            return "INT_FORNEY" if bare else f"INT_FORNEY_{d['I']}.{d['M']}"
        return "INT_CONV"
    depth = args.get("depth", ((d.get("params") or {}).get("depth") or {}).get("default"))
    if _int(depth):
        return "INT" if bare else f"INT_I{depth}"
    perm = d.get("perm")
    n = len(perm) if isinstance(perm, list) else perm.get("n") if isinstance(perm, dict) else None
    how = {"bit_reversed": "BITREV", "congruential": "PSEUDO"}.get(perm.get("kind") if isinstance(perm, dict) else None, "BLOCK")
    return f"INT_{how}_{n}" if _int(n) and not bare else f"INT_{how}"

def _scrambler(spec):
    name = spec.get("name") or spec.get("sequence")
    if "phases" in spec or isinstance(name, dict) and "phases" in name:
        return None
    if not isinstance(name, str):
        return "SCR"
    base = name.split("/")[-1]
    if base in ROTATIONS:
        return None
    return SCRAMBLERS.get(base, f"SCR_{base.upper().replace('_', '-')}")

def _framing(name):
    """The framing a frame definition is a kind of: AIS's is hdlc"""
    seen = set()
    while name not in seen:
        seen.add(name)
        path = _config.find("frame", name)
        parent = json.loads(Path(path).read_text()).get("extends") if path is not None else None
        if not isinstance(parent, str):
            break
        name = parent
    return str(name).split("_")[0]

def _everywhere(steps):
    for spec in steps:
        yield spec
        for branch in (spec.get("branches") or {}).values():
            yield from _everywhere(branch)

def _modulation_of(steps):
    first = lambda key, value: next((s for s in steps if s.get(key) == value), None)
    spec = first("symbol", "constellation")
    name = spec and (spec.get("name") or spec.get("shape"))
    differential = any(s.get("symbol") == "differential" for s in steps)
    out = modulation(name, differential) if isinstance(name, str) else None
    bits = _mapping(spec) if out and not differential else "" # (said of symbols that are the modulation, not of FM levels)
    pulse = str((first("wave", "shape") or {}).get("pulse") or "")
    if pulse.startswith("halfsine/msk"):
        out = "MSK"
    elif first("wave", "stagger") and out in (None, "QPSK"):
        out = "OQPSK"
    keying = first("symbol", "keying")
    if keying is not None:
        key = str(keying.get("name"))
        if key == "cyclic/lora":
            sf = (keying.get("args") or {}).get("sf")
            return f"CSS_SF{sf}" if _int(sf) else "CSS"
        return KEYINGS.get(key, out)
    fm = first("wave", "fm")
    if fm is not None:
        if out is None:
            return "FSK" if "h" in fm else "FM"
        levels = 2 if out in ("BPSK", "OOK") else int(m[1]) if (m := re.match(r"(\d+)ASK", out)) else None
        return f"{levels}FSK" if levels else f"FM:{out}"
    if first("wave", "am"):
        return "OOK" if out in (None, "BPSK", "OOK") else f"AM:{out}"
    cpm = first("wave", "cpm")
    if cpm is not None:
        kind = str(cpm.get("name") or "cpm")
        return CPM.get(kind, kind.split("/")[0].upper())
    if first("wave", "vsb"):
        return "VSB"
    if any(s.get("wave") == "ofdm" for s in _everywhere(steps)):
        return f"OFDM:{out}{bits}" if out else "OFDM"
    if out and any(s.get("symbol") == "spread" and s.get("sequence") in SPREADS for s in steps):
        return f"DSSS:{out}{bits}"
    return out + bits if out and out != "MSK" else out

def _layer(spec, driven):
    bare = spec.get("id") in driven
    kind = spec.get("code")
    if kind == "fec":
        return code(spec["name"], bare) if isinstance(spec.get("name"), str) else "FEC"
    if kind == "interleave":
        return interleaver(spec, bare)
    if kind == "scramble":
        return _scrambler(spec)
    if kind == "line" and isinstance(spec.get("name"), str):
        base = spec["name"].split("/")[-1]
        return LINES.get(base, base.upper())
    link = spec.get("link")
    if link == "framing" and isinstance(spec.get("name"), str):
        return _framing(spec["name"])
    if link == "crc" and isinstance(spec.get("name"), str):
        base = spec["name"].split("/")[-1].upper().replace("_", "-")
        return base if base.startswith("CRC") else f"CRC_{base}"
    return None

def layers(steps, driven=(), branches=3):
    """The words of the steps that code, scramble, check and frame, in their order. driven: the ids of steps whose
    definition each frame names; branches: how many ways of a branch are written out, the rest "..."
    """
    out = []
    for spec in steps:
        if "branch" in spec:
            ways = list(dict.fromkeys(w for b in (spec.get("branches") or {}).values()
                                      if (w := ":".join(layers(b, driven)))))
            if len(ways) == 1:
                out.append(ways[0])
            elif ways:
                out.append("{" + "|".join(ways[:branches] + (["..."] if len(ways) > branches else [])) + "}")
        elif (word := _layer(spec, driven)):
            out.append(word)
    return out

def of_steps(steps, inverted_spectrum=False, driven=(), pulse=None, mod=None):
    """The summary of profile steps. pulse, mod: what was measured, for steps that start after the pulse or the
    constellation (a detection's)"""
    shape = next((s.get("pulse") for s in steps if s.get("wave") == "shape"), pulse)
    demap = next((s for s in steps if s.get("symbol") == "constellation"), None)
    what = _modulation_of(steps) or (modulation(mod) if mod else None)
    if demap is not None and demap.get("id", "constellation") in driven:
        what = "ACM"
    words = [_pulse(shape) if isinstance(shape, str) else None, what, "Inverted" if inverted_spectrum else None]
    return ":".join([w for w in words if w] + layers(steps, driven))

def summary(name, inverted_spectrum=False, **params):
    """Profile `name`'s layers in one line (see the module), with `params` for a variant of it"""
    from . import load
    obj = load(name, **params).obj
    driven = {target for control in (obj.get("controls") or {}).values()
              for target, keys in (control.get("drive") or {}).items() if "name" in keys}
    return of_steps(obj["steps"], inverted_spectrum, driven)

def of_profile(name, inverted_spectrum=False, params=None):
    """`summary`, or None for a profile that can't be loaded here: a line for a display, which is shown without it"""
    try:
        return summary(name, bool(inverted_spectrum), **(params or {})) or None
    except Exception:
        return None

def baud_of(name, params=None):
    """The symbol rate profile `name` is defined at, None for one that leaves it open"""
    from .catalogue import info
    try:
        baud = info(name, **(params or {})).requires.get("baud")
    except Exception: # (the summary goes without it)
        return None
    return baud if isinstance(baud, (int, float)) else None

def placed(line, offset=None, cf=0.0, baud=None):
    """`line` behind where the signal is and its symbol rate, as far as they are known: "1251.2500MHz:1.3333MBd:RRC...".
    offset: from the center [Hz], written signed, in kHz, where no center frequency is known. None without a line"""
    if not line:
        return None
    words = []
    if offset is not None:
        words.append(f"{(cf + offset)/1e6:.4f}MHz" if cf else f"{offset/1e3:+.1f}kHz")
    if baud:
        scale, unit = next(((s, u) for s, u in ((1e6, "MBd"), (1e3, "kBd")) if baud >= 0.999995*s), (1.0, "Bd"))
        words.append(f"{baud/scale:.5g}{unit}")
    return ":".join([*words, line])

def of_signal(signal, cf=0.0):
    """The summary of a signals file's entry, with its place and rate; None where nothing is known of its layers"""
    d = signal.get("demod") or {}
    if not d.get("profile"):
        return d.get("summary") # (as identify said it: nothing else knows it)
    baud = d.get("baud") or (baud_of(d["profile"], d.get("params")) if d.get("profile") else None) or signal.get("baud")
    return placed(of_demod(d), d.get("offset", signal.get("offset")), cf, baud)

def of_demod(demod):
    """The layers of the profile a signals file's `demod` names, None without one"""
    if not demod or not demod.get("profile"):
        return None
    return of_profile(demod["profile"], demod.get("inverted_spectrum"), demod.get("params"))
