"""Where a profile's parallel region starts, and whether it can (rpps.parallel)

A profile marks the first step of the region: `"parallel": "<step id>"`. Everything from there on runs frame by frame, and
the steps before it (the serial front) find the frames and decide their parameters. The loader refuses a region that
could not give the same result as the serial runner:

  * every step in it has frame scope (`SCOPE`): nothing carried from one frame to the next. An operator that is frame
    scoped only when a control restarts it (`SCOPE_NEEDS`, a scrambler's `length` or `frame`) needs the profile's controls to drive one of those;
  * no header in it publishes: a publisher in the region would set parameters of frames already being processed, so a
    header sits in the front and the region takes its resolved fields;
  * no change reaches back across the boundary: a late change (a step driven by a header after it) needs a re-run, which
    only the serial runner does.
"""
from dataclasses import dataclass

from .. import _strings
from ..base.rpps import FRAME
from ..errors import ConfigError

_s = _strings.of(__name__)

@dataclass
class Region:
    """first: index in the profile's steps of the first parallel step; steps: the region's steps;
    driven: {step id: {parameter}} the front resolves for every frame (what controls drive in the region)"""
    first: int
    steps: list
    driven: dict

    def __repr__(self):
        return f"<Region from {self.steps[0].id}: " + " ".join(s.id for s in self.steps) + ">"

def scope_of(step, driven=()):
    """FRAME when every receive operator of the step is frame scoped (given the parameters a control drives), else STREAM"""
    ops = [op for _, op in step.rx]
    why = []
    for op in ops:
        if op.SCOPE != FRAME:
            why.append(f"{type(op).__name__} keeps state across frames")
        else:
            needs = list(op.SCOPE_NEEDS)
            if needs and not any(p in driven for p in needs):
                why.append(f"{type(op).__name__} restarts at a frame start only when a control drives one of {needs}")
    return ("stream", why) if why else ("frame", [])

def plan(marker, steps, controls, where):
    """The Region for `marker` (a step id, or None for no region), checked as above; `controls` is {header id: Entry}"""
    if marker is None:
        return None
    ids = [s.id for s in steps]
    if ids.count(marker) != 1:
        raise ConfigError(_s.parallel_starts_at_step_ids(where=where, marker=marker, no_such_step='no such step' if marker not in ids else 'several steps have that id', ids=ids))
    first = ids.index(marker)
    region = steps[first:]
    in_region = {s.id for s in region}
    driven = {}
    for header, entry in controls.items():
        for sid, params in entry.drive.items():
            if sid in in_region:
                driven.setdefault(sid, set()).update(params)
        if header in in_region:
            raise ConfigError(_s.parallel_from_but_publishes_fields_and(where=where, marker=marker, header=header))
        for sid, params in entry.drive.items():
            loads = [p for p in params for s in region if s.id == sid and s.is_load_arg(p)]
            if loads:
                raise ConfigError(_s.drives_which_builds_the_step_again(where=where, header=header, sid=sid, loads=loads[0]))
        for sid in entry.drive:
            if sid in ids and ids.index(sid) < ids.index(header) and ids.index(sid) >= first:
                raise ConfigError(_s.drives_after_the_fact_a_late(where=where, header=header, sid=sid))
    for st in region:
        s, why = scope_of(st, driven.get(st.id, ()))
        if s != FRAME:
            raise ConfigError(_s.step_is_in_the_parallel_region(where=where, st_id=st.id, st_category=st.category, st_kind=st.kind, marker=marker, join_why='; '.join(why)))
    return Region(first, region, {k: sorted(v) for k, v in driven.items()})
