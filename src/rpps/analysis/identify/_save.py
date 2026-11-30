"""`save`: what `solve` found, as definitions and, where it can be run as found, a profile"""
from ... import _config

def save(layers, name, dest=None, mod=None, overwrite=False, missing=()):
    """Save `solve`'s layers [(hypothesis, Guess or None)]: each guessed definition as <folder>/guess/<name> (a second one
    of a folder <name>_2), and, when every layer is a step of a profile as found (it starts at the first bit, upright),
    the profile guess/<name> that decodes the bits. Returns (files, why): the files written, the profile last, and why
    there is no profile (None when there is one)

    dest: a config directory laid out like config/ (default the first added with rp.add_config_path)
    mod: the constellation, when the bits are a symbol stream's decisions: the profile starts with it
    missing: what else the layers do not cover (reasons there is no profile)"""
    steps, files, why, used = [], [], list(missing), {}
    if mod is not None:
        steps.append({"symbol": "constellation", "name": mod} if _config.find("constellation", mod) is not None
                     else {"symbol": "constellation", "shape": mod})
    for h, g in layers:
        ref = None
        if g is not None and g.definition.get("type") != "additive": # (its sequence and restarts are not known)
            folder = g.FOLDER[g.kind]
            used[folder] = used.get(folder, 0) + 1
            ref = name.lower() if used[folder] == 1 else f"{name.lower()}_{used[folder]}"
            files.append(g.save(ref, dest, overwrite))
        step, no = _step(h, g, ref)
        if no:
            why.append(f"{h.kind} {h.name}: {no}")
        elif step:
            steps.append(step)
    if not layers:
        why.append("nothing was found")
    elif not why and not steps:
        why.append("no layer is a step")
    if not why:
        obj = {"comment": "found by rpps.analysis.identify.solve: " + ", ".join(h.name for h, _ in layers), "steps": steps}
        files.append(_config.save("profile", "profile", f"guess/{name.lower()}", obj, dest, overwrite))
    return files, "; ".join(why) or None

def _step(h, g, ref):
    """(the profile step of a layer, None) or (None, why it has none); (None, None) for a layer that needs no step"""
    p = h.params
    late = [f"{k.replace('_', ' ')} {p[k]}" for k in ("offset", "bit_offset", "byte_phase", "phase", "polarity", "interleaver",
                                                      "lsb_first") if p.get(k)]
    if h.kind == "scrambler":
        if p.get("config"):
            return {"code": "scramble", "name": f"feedthrough/{p['config']}"}, None
        if not p.get("taps"):
            return None, None # (the bits have structure of their own: no scrambler to take off)
        return ({"code": "scramble", "name": f"feedthrough/guess/{ref}"}, None) if ref else (None, "no definition guessed")
    if h.kind in ("rs", "rs-blind", "block-blind"):
        if p.get("depth", 1) > 1:
            late.append(f"interleaved {p['depth']} deep")
        if late:
            return None, f"its codewords are not as the bits start ({', '.join(late)}): add the step that aligns them"
        if h.coding:
            return {"code": h.coding[0], "name": h.coding[1]}, None
        return ({"code": "block", "name": f"guess/{ref}"}, None) if ref else (None, "no definition guessed")
    if h.kind == "hdlc":
        return {"link": "frame", "name": "hdlc"}, None
    return None, "no profile step does it as found"
