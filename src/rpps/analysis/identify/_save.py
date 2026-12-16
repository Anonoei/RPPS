"""`save`: what `bits` found, as definitions and, where every layer can be run, a profile"""
import numpy as np

from ... import _config

LSB = [7, 6, 5, 4, 3, 2, 1, 0] # A byte's bits, last first

def save(layers, name, dest=None, mod=None, overwrite=False, frames=None):
    """Save `bits`'s layers [(hypothesis, Guess or None)]: each guessed definition as <folder>/guess/<name> (a second one
    of a folder <name>_2), and, when every layer can be run, the profile guess/<name> that decodes the bits, with the
    steps that align each layer where its words start (`sync skip`, an inversion, a byte's bits turned round). Returns
    (files, why): the files written, the profile last, and why there is no profile (None when there is one)

    dest: a config directory laid out like config/, or a config path's name (default the first added with
        rp.add_config_path)
    mod: the constellation, when the bits are a symbol stream's decisions: the profile starts with it
    frames: (word, period) when they are the payload bits of frames among the symbols: the unique word's symbols and the
        frame's length. The profile finds the frames by the word and takes it off (needs `mod`)"""
    steps, define, files, why, used = [], {}, [], [], {}
    key = name.lower()
    def write(domain, category, ref, obj):
        files.append(_config.save(domain, category, ref, obj, dest, overwrite))
    if frames is not None:
        if mod is None:
            raise ValueError("save: frames among symbols need the constellation (mod)")
        word, period = np.asarray(frames[0], np.complex128), int(frames[1])
        define["word"] = {"data": period - len(word),
                          "runs": [{"at": 0, "values": [[round(float(v.real), 4), round(float(v.imag), 4)] for v in word]}]}
        steps += [{"sync": "frame", "layout": {"$use": "word"}, "length": period, "scale": True},
                  {"symbol": "pilots", "layout": {"$use": "word"}, "repeat": True}]
    if mod is not None:
        steps.append({"symbol": "constellation", "name": mod} if _config.find("constellation", mod) is not None
                     else {"symbol": "constellation", "shape": mod})
    front = len(steps)
    for h, g in layers:
        ref = None
        if g is not None:
            folder = g.folder
            used[folder] = used.get(folder, 0) + 1
            ref = key if used[folder] == 1 else f"{key}_{used[folder]}"
            files.append(g.save(ref, dest, overwrite))
        more, no = _steps(h, ref)
        if no:
            why.append(f"{h.kind} {h.name}: {no}")
            continue
        for st in more:
            if st.get("name") == _LSB_STEP:
                if not any(f.stem == f"{key}_lsb" for f in files):
                    write("interleave", "interleave", f"block/guess/{key}_lsb",
                          {"type": "block", "comment": "each byte's bits, last first (found by rpps.analysis.identify.bits)",
                           "map": "from", "perm": LSB})
                st = {**st, "name": f"block/guess/{key}_lsb"}
            steps.append(st)
    if not layers:
        why.append("nothing was found")
    elif not why and len(steps) == front:
        why.append("no layer is a step")
    if not why:
        obj = {"comment": "found by rpps.analysis.identify.bits: " + ", ".join(h.name for h, _ in layers),
               **({"define": define} if define else {}), "steps": steps}
        write("profile", "profile", f"guess/{key}", obj)
    return files, "; ".join(why) or None

_LSB_STEP = "lsb" # (replaced by the definition's name once it is written)

def _skip(n):
    return [{"sync": "skip", "count": int(n)}] if n else []

def _invert(p):
    return [{"code": "line", "name": "invert"}] if p.get("polarity") else []

def _steps(h, ref):
    """(the profile steps of a layer, None) or (None, why it has none); [] for a layer that needs no step"""
    p = h.params
    if h.kind == "scrambler-additive":
        if p.get("scramblers"):
            return None, "known feedthrough scramblers over repeating data explain it: add their steps"
        if not p.get("aligned"):
            every = f" (its stretches come again every {p['restart']} bits)" if p.get("restart") else ""
            return None, f"where its sequence starts is not known{every}: set the saved scrambler's seed and period"
        return ([{"code": "scramble", "name": f"additive/guess/{ref}"}], None) if ref else (None, "no definition guessed")
    if h.kind == "scrambler":
        if p.get("config"):
            return [{"code": "scramble", "name": f"feedthrough/{p['config']}"}], None
        if not p.get("taps"):
            return [], None # (the bits have structure of their own: no scrambler to take off)
        return ([{"code": "scramble", "name": f"feedthrough/guess/{ref}"}], None) if ref else (None, "no definition guessed")
    if h.kind == "hdlc":
        return _invert(p) + [{"link": "frame", "name": "hdlc"}], None
    if h.kind == "conv-config": # (a code there is a definition of)
        return _skip(p.get("offset", 0)) + [{"code": h.coding[0], "name": h.coding[1]}], None
    if h.kind not in ("rs", "rs-blind", "block-blind"):
        return None, "no profile step does it as found"
    block = [{"code": h.coding[0], "name": h.coding[1]}] if h.coding else (
        [{"code": "block", "name": f"guess/{ref}"}] if ref else None)
    if block is None:
        return None, "no definition guessed"
    if h.kind == "block-blind":
        return _skip(p.get("offset", 0)) + _invert(p) + block, None
    if p.get("depth", 1) > 1:
        return None, f"its codewords are interleaved {p['depth']} deep: add the deinterleaver"
    start = _skip(p.get("bit_offset", 0)) + _invert(p)
    if h.kind == "rs-blind":
        turn = [{"code": "interleave", "name": _LSB_STEP}] if p.get("lsb_first") else []
        return start + turn + _skip(8*p.get("phase", 0)) + block, None
    if not p.get("interleaver"):
        return start + _skip(8*p.get("byte_phase", 0)) + block, None
    # Behind a Forney interleaver (`scan_rs`): from byte `branch` it is undone, and a codeword starts `phase` bytes past
    # the deinterleaver's own delay
    from ... import code
    delay = code.load(f"interleave/{p['interleaver']}").encoder.delay
    return (_skip(p.get("bit_offset", 0) + 8*p["branch"]) + _invert(p)
            + [{"code": "interleave", "name": p["interleaver"]}] + _skip(8*(delay + p["phase"])) + block), None
