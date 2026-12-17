"""A charted definition (rpps.profile._chart) as a terminal tree, a Mermaid flowchart and a page"""
import json
import re
import textwrap
from html import escape

from . import settings

def _title(s):
    out = f"{s['category']} {s['kind']}"
    if s.get("method"):
        out += f" ({s['method']})"
    if s.get("id") and s["id"] != s["kind"]:
        out += f"  '{s['id']}'"
    return out

def _unit(v, unit):
    for scale, p in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= scale:
            return f"{v/scale:.6g} {p}{unit}"
    return f"{v:.6g} {unit}"

def size(n):
    return f"{n/2**20:.1f} MB" if n >= 2**20 else f"{n/2**10:.0f} kB" if n >= 2**10 else f"{n} B"

def needs(d):
    """[(what, said)] a profile's "requires" in words"""
    r, out = d.get("requires") or {}, []
    if "Fs" in r:
        out.append(("sample rate", _unit(r["Fs"], "S/s")))
    if "baud" in r:
        out.append(("symbol rate", _unit(r["baud"], "Bd")))
    elif r and "Fs" not in r:
        out.append(("symbol rate", "any (given or measured)"))
    if "bw" in r:
        out.append(("bandwidth", _unit(r["bw"], "Hz")))
    if "min_samples" in r:
        n = r["min_samples"]
        out.append(("samples", f"at least {n:,.0f}" + (f" ({_unit(n/r['Fs'], 's')})" if r.get("Fs") else "")))
    if r.get("input") not in (None, "baseband"):
        out.append(("input", r["input"]))
    if r.get("from_cf"):
        out.append(("from the center frequency", ", ".join(r["from_cf"])))
    return out

def held(d):
    """What the built receiver holds, in words; "" for a definition that is not a profile"""
    return f"{size(d['memory'])} of arrays as built (tables made at first use, and codes a header may load, are not in it)" \
        if "memory" in d else ""

def _param(p, named=True):
    out = (f"{p['name']} = " if named else "") + json.dumps(p['value'])
    more = []
    if p.get("default") is None:
        more.append("required" if p.get("value") is None else "no default: the example")
    if "choices" in p:
        c = [str(x) for x in p["choices"]]
        more.append("one of " + (", ".join(c) if len(c) <= 12 else ", ".join(c[:10]) + f", ... ({len(c)})"))
    if "type" in p:
        more.append(p["type"] + (f" {p.get('min', '')}..{p.get('max', '')}" if "min" in p or "max" in p else ""))
    if "table" in p:
        more.append(f"a row of table {p['table']}")
    return out + (f"  [{'; '.join(more)}]" if more else "")

def nested(steps):
    """The steps as they are drawn: the branches under another ("under") are a split of their own after its steps"""
    out = []
    for s in steps:
        if s["category"] != "branch":
            out.append(s)
            continue
        def hung(above):
            made = []
            for b in s["branches"]:
                if b.get("under", "") != above:
                    continue
                chain, below = nested(b["steps"]), hung(b["name"])
                if below:
                    chain.append({"category": "branch", "kind": "", "id": f"after {b['name']}", "after": b["name"],
                                  "branches": below, "uses": [], "settings": {}})
                made.append({**b, "steps": chain})
            return made
        out.append({**s, "branches": hung("")})
    return out

def _split(s):
    return f"then, by what {s['after']} read" if s.get("after") else f"branch {s['id']}"

# ---- terminal

def text(d, width=110):
    out = []
    def wrap(s, pad, first=None):
        out.extend(textwrap.wrap(s, width, initial_indent=pad if first is None else first, subsequent_indent=pad,
                                 break_long_words=False, break_on_hyphens=False) or [pad if first is None else first])
    def head(s):
        out.append("")
        out.append(s)
    out.append(d["ref"] + (f"  [{', '.join(d['tags'])}]" if d["tags"] else "") + ("  (abstract: load a child)" if d.get("abstract") else ""))
    if d["comment"]:
        wrap(d["comment"], "  ")
    if d["standard"]:
        wrap(d["standard"], "         ", "  ref:   ")
    if d.get("link"):
        wrap("; ".join(f"{k} {', '.join(v)}" for k, v in d["link"].items()), "         ", "  link:  ")
    out.append(f"  file:  {d['file']}")
    for key, label in (("parents", "extends"), ("children", "extended by"), ("named_by", "named by")):
        if d.get(key):
            wrap(", ".join(d[key]), "    ", f"  {label}: ")
    if d.get("error"):
        wrap(d["error"], "    ", "  does not build: ")
    if needs(d) or d["params"]:
        head("Needs")
        for k, v in needs(d):
            out.append(f"  {k:14s} {v}")
        for p in d["params"]:
            wrap(_param(p) + (f"  {p['comment']}" if p["comment"] else ""), "        ", "  param ")
    if d.get("detect"):
        x = d["detect"]
        wrap(f"found at acquisition: {', '.join(x['found'])}" + (f"; learned from the signaling: {', '.join(x['learned'])}" if x["learned"] else ""),
             "    ", "  ")
    if held(d):
        head("Memory")
        wrap(held(d), "  ")
    if d["steps"]:
        head("Steps (receive order)")
        _tree(d, nested(d["steps"]), "  ", out, wrap)
    if d["left_out"]:
        head("Left out with these params")
        for s in d["left_out"]:
            wrap(f"{s['step']} '{s['id']}' when {s['when']}", "      ", "  ")
    if d["controls"]:
        head("Controls (a header's fields drive later steps)")
        for c in d["controls"]:
            wrap(f"{c['from']} -> {c['to']}.{c['param']} = {c['value']}", "        ", "  ")
            if c["may_load"]:
                wrap("loads one of " + ", ".join(c["may_load"][:12]) + (" ..." if len(c["may_load"]) > 12 else ""), "          ")
    if d["kinds"]:
        head("Messages")
        for k, s in d["kinds"].items():
            link = d["capture"].get(k)
            out.append(f"  {k:16s} from step {s}" + (f"  (captured as {link})" if link else ""))
    if d["uses"]:
        head("Definitions used")
        seen = set()
        def defs(refs, pad):
            for i, r in enumerate(refs):
                last = i == len(refs) - 1
                e = d["definitions"].get(r, {})
                again = r in seen
                line = r + (f"  - {e['about']}" if e.get("about") and not again else "") + ("  (above)" if again and e.get("uses") else "")
                wrap(line, pad + ("   " if last else "│  ") + "    ", pad + ("└─ " if last else "├─ "))
                if not again:
                    seen.add(r)
                    defs(e.get("uses", []), pad + ("   " if last else "│  "))
        defs(d["uses"], "  ")
    return "\n".join(out) + "\n"

def _tree(d, steps, pad, out, wrap):
    for i, s in enumerate(steps):
        last = i == len(steps) - 1
        tee, bar = ("└─ ", "   ") if last else ("├─ ", "│  ")
        if s["category"] == "branch":
            out.append(f"{pad}{tee}{_split(s)}" + (f"  (frames of {s['frame']} items)" if isinstance(s.get("frame"), int) else ""))
            for j, b in enumerate(s["branches"]):
                end = j == len(s["branches"]) - 1
                inner = pad + bar + ("   " if end else "│  ")
                wrap(f"[{b['name']}]" + (f"  if {b['if']}" if b["if"] else "  always"), inner + "    ",
                     f"{pad}{bar}{'└─ ' if end else '├─ '}")
                if b["take"]:
                    wrap("takes " + b["take"], inner + "    ", inner + "  ")
                _tree(d, b["steps"], inner, out, wrap)
            continue
        flags = "" if s["receive"] else "  (transmit only)"
        if s.get("message"):
            flags += f"  -> {s['message']} messages"
        out.append(f"{pad}{tee}{_title(s)}{flags}")
        if s["does"]:
            wrap(s["does"], pad + bar + "   ")
        if s["uses"]:
            wrap("uses " + ", ".join(s["uses"]), pad + bar + "        ", pad + bar + "   ")

# ---- Mermaid

def _label(*lines):
    return "<br/>".join(re.sub(r"[\"\[\]{}|<>]", lambda m: f"#{ord(m.group())};", str(x)) for x in lines if x)

def mermaid(d):
    out = ["flowchart TD"]
    nodes, n = {}, [0]
    def node(label, shape=("[", "]")):
        n[0] += 1
        name = f"n{n[0]}"
        out.append(f'  {name}{shape[0]}"{label}"{shape[1]}')
        return name
    need = [f"{k}: {v}" for k, v in needs(d)]
    prev = node(_label(d["ref"], *need), ("([", "])"))
    def chain(steps, prev, first_label=""):
        for s in steps:
            if s["category"] == "branch":
                fork = node(_label(_split(s)), ("{{", "}}"))
                out.append(f"  {prev} --> {fork}")
                nodes[s["id"]] = fork
                for b in s["branches"]:
                    out.append(f'  subgraph b_{n[0]}_{len(out)}["{_label(b["name"])}"]')
                    out.append("    direction TB")
                    gate = _label(b["if"] and "if " + b["if"], b["take"] and "takes " + b["take"])
                    chain(b["steps"], fork, gate)
                    out.append("  end")
                continue
            uses = [u.split("/", 1)[1] for u in s["uses"]]
            me = node(_label(_title(s), *uses[:4], len(uses) > 4 and f"+{len(uses) - 4} more"))
            nodes[s["id"]] = me
            arrow = f'-->|"{first_label}"|' if first_label else "-->"
            out.append(f"  {prev} {arrow} {me}")
            prev, first_label = me, ""
        return prev
    chain(nested(d["steps"]), prev)
    if not d["steps"]:
        for u in d["uses"]:
            me = node(_label(u))
            out.append(f"  {prev} --> {me}")
    edges = {}
    for c in d["controls"]:
        if c["from"] in nodes and c["to"] in nodes:
            edges.setdefault((c["from"], c["to"]), []).append(c["param"])
    for (a, b), params in edges.items():
        out.append(f'  {nodes[a]} -.->|"{_label(", ".join(params))}"| {nodes[b]}')
    return "\n".join(out) + "\n"

# ---- a page

_STYLE = """
:root { color-scheme: light dark; --bg:#fafaf8; --ink:#1d1f21; --dim:#5f6670; --line:#c9ccd1; --card:#fff; --accent:#2f6f6a;
  --signal:#8a6d1d; --sync:#2f6f6a; --wave:#3a5ba0; --symbol:#6c4a9e; --code:#9e3d54; --link:#3f7a3a; --grid:#3a5ba0; --branch:#5f6670;
  --control:#c2571a }
@media (prefers-color-scheme: dark) { :root { --bg:#16181b; --ink:#e6e7e9; --dim:#9aa2ad; --line:#3a3f47; --card:#1f2226; --accent:#7cc4bd;
  --signal:#d9b45a; --sync:#7cc4bd; --wave:#8fb0f0; --symbol:#bb9cea; --code:#ee8ea4; --link:#93cf8c; --grid:#8fb0f0; --branch:#9aa2ad;
  --control:#f0935a } }
body { margin:0; padding:24px; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, sans-serif }
h1 { font-size:22px; margin:0 0 4px } h2 { font-size:15px; margin:28px 0 8px; color:var(--accent) }
p { margin:4px 0; max-width:90ch } .dim { color:var(--dim) } code, .mono { font-family:ui-monospace, monospace; font-size:12.5px }
table { border-collapse:collapse } td, th { padding:3px 14px 3px 0; vertical-align:top; border-bottom:1px solid var(--line); text-align:left }
.wide { overflow-x:auto; padding-bottom:8px }
.chip { display:inline-block; margin:4px 4px 0 0; padding:1px 7px; border:1px solid var(--line); border-radius:10px; background:none;
  color:inherit; cursor:pointer; font:12px ui-monospace, monospace; text-align:left; overflow-wrap:anywhere }
.chip:hover, .chip:focus-visible { border-color:var(--accent) }
svg.flow { display:block } svg.flow text { fill:var(--ink); font:12px system-ui, sans-serif } svg.flow text.dim { fill:var(--dim) }
svg.flow text.rep { fill:var(--dim); font:10.5px ui-monospace, monospace }
svg.flow .box { fill:var(--card); stroke:var(--line) }
svg.flow .frame { fill:none; stroke:var(--dim); stroke-opacity:.45 } svg.flow .node { cursor:pointer }
svg.flow .node:hover .box, svg.flow .node:focus-visible .box { stroke:var(--accent); stroke-width:2 }
svg.flow .edge { stroke:var(--dim); stroke-width:1.5; fill:none }
svg.flow .ctl { stroke-width:1.4; stroke-dasharray:5 4; fill:none }
svg.flow .end { fill:var(--bg); stroke:var(--dim) } svg.flow text.driven { fill:var(--control); font:10.5px ui-monospace, monospace }
svg.flow.nocontrols .ctl, svg.flow.nocontrols text.driven { display:none }
svg.flow.fit { width:100%; height:auto }
ul.tree { list-style:none; margin:0; padding-left:18px; border-left:1px solid var(--line) }
#panel { position:fixed; right:16px; bottom:16px; width:min(520px, calc(100vw - 32px)); max-height:70vh; overflow:auto; background:var(--card);
  border:2px solid var(--accent); border-radius:8px; padding:12px 14px; box-shadow:0 8px 30px rgb(0 0 0 / .3) }
#panel[hidden] { display:none }
"""

_SCRIPT = """
const data = id => JSON.parse(document.getElementById(id).textContent);
const defs = data('defs'), steps = data('steps'), panel = document.getElementById('panel');
const el = (tag, text, cls) => { const x = document.createElement(tag); if (text) x.textContent = text; if (cls) x.className = cls; return x };
function chip(ref) { const b = el('button', ref, 'chip'); b.dataset.ref = ref; return b }
function show(title, ...parts) {
  const close = el('button', 'close', 'chip'); close.id = 'close';
  const h = el('p'); h.append(el('b', title), ' ', close);
  panel.replaceChildren(h, ...parts.filter(Boolean)); panel.hidden = false }
function chips(label, refs) { if (!refs || !refs.length) return null; const p = el('p', label + ' '); refs.forEach(r => p.append(chip(r))); return p }
function list(label, items) { if (!items.length) return null; const d = el('div'); d.append(el('p', label, 'dim'));
  items.forEach(i => d.append(el('p', i, 'mono'))); return d }
function step(i) {
  const s = steps[i];
  show(s.title, s.about && el('p', s.about), s.comment && el('p', s.comment),
    s.operator && el('p', 'operator ' + s.operator + (s.takes ? ':  ' + s.takes + ' to ' + s.gives : ''), 'dim mono'),
    s.where && el('p', s.where, 'dim'), s.memory && el('p', 'holds ' + s.memory, 'dim'), list('as written', Object.entries(s.spec).map(([k, v]) => k + ': ' + JSON.stringify(v))),
    list('driven by', s.driven), list('drives', s.drives), s.message && el('p', 'gives ' + s.message + ' messages'), chips('uses', s.uses)) }
document.addEventListener('click', e => {
  const node = e.target.closest('[data-step]'), ref = e.target.dataset && e.target.dataset.ref;
  if (node) return step(+node.dataset.step);
  if (ref === undefined) { if (!panel.contains(e.target) || e.target.id === 'close') panel.hidden = true; return }
  const d = defs[ref] || {};
  show(ref, el('p', d.comment || 'No description.'), d.standard && el('p', d.standard, 'dim'), d.file && el('p', d.file, 'dim mono'),
    chips('uses', d.uses)) });
document.addEventListener('keydown', e => { if (e.key === 'Escape') panel.hidden = true;
  if ((e.key === 'Enter' || e.key === ' ') && e.target.dataset && e.target.dataset.step !== undefined) { e.preventDefault(); step(+e.target.dataset.step) } });
const flow = document.querySelector('svg.flow');
for (const [id, cls] of [['fit', 'fit'], ['nocontrols', 'nocontrols']]) {
  const box = document.getElementById(id); if (box) box.addEventListener('change', () => flow.classList.toggle(cls, box.checked)) }
"""

def _chips(refs):
    return "".join(f'<button class="chip" data-ref="{escape(r)}">{escape(r)}</button>' for r in refs)

# ---- the flow chart (SVG, laid out here: the page needs nothing from elsewhere)

_LANES = ("--control", "--sync", "--wave", "--symbol") # control lines, a colour a driving step

def _clip(s, n):
    s = str(s)
    return s if len(s) <= n else s[:n - 3] + "..."

def _flat(steps, where=""):
    """Every step with the branch it is in, in drawing order"""
    for s in steps:
        if s["category"] == "branch":
            yield s, where
            for b in s["branches"]:
                yield from _flat(b["steps"], f"{where + ', ' if where else ''}branch {b['name']}")
        else:
            yield s, where

def _width(steps):
    w = settings.chart_render.WIDTH
    for s in steps:
        if s["category"] == "branch":
            w = max(w, sum(_frame(b) for b in s["branches"]) + settings.chart_render.BETWEEN*(len(s["branches"]) - 1))
    return w

def _frame(b):
    """A branch's width: its chain's, and the frame round it"""
    return _width(b["steps"]) + 2*settings.chart_render.PAD

def _gate(b):
    """The lines that say which frames and items a branch gets"""
    return [line for t in (b["if"] and "if " + b["if"], b["take"] and "takes " + b["take"]) if t
            for line in textwrap.wrap(t, settings.chart_render.LINE)]

def _terminator(cx, y, said, out):
    w = min(max(7*len(said) + 28, 90), settings.chart_render.WIDTH)
    out.append(f'<rect class="end" x="{cx - w/2:g}" y="{y:g}" width="{w:g}" height="{settings.chart_render.END}" rx="{settings.chart_render.END/2:g}"/>'
               f'<text x="{cx:g}" y="{y + 18:g}" text-anchor="middle">{escape(_clip(said, 36))}</text>')

def _lay(steps, x, y, width, above, out, boxes, driven):
    """Draw `steps` down from y, centred in [x, x + width]; above: the point the first one hangs from. -> the bottom"""
    cx = x + width/2
    def edge(to_y, label=""):
        ax, ay = above
        out.append(f'<path class="edge" marker-end="url(#arrow)" d="M{ax:g} {ay:g}V{ay + 12:g}H{cx:g}V{to_y:g}"/>')
        if label:
            out.append(f'<text class="rep" x="{cx + 6:g}" y="{to_y - 7:g}">{escape(label)}</text>')
    last = ""
    for s in steps:
        left, branch = cx - settings.chart_render.WIDTH/2, s["category"] == "branch"
        edge(y, s.get("takes", ""))
        i = len(boxes)
        boxes.append((s, left, y))
        title = _split(s) if branch else f"{s['category']} {s['kind']}" + (f" ({s['method']})" if s.get("method") else "")
        second = (f"id {s['id']}" if not branch and s["id"] != s["kind"] else
                  f"frames of {s['frame']} items" if isinstance(s.get("frame"), int) else s.get("operator", ""))
        third = f"to {s['message']} messages" if s.get("message") else s.get("does", "")
        fourth = "; ".join(f"{a}: {', '.join(dict.fromkeys(ps))}" for a, ps in driven.get(s["id"], {}).items())
        inset = 22 if branch else 14
        lines = "".join(f'<text x="{left + inset:g}" y="{y + dy:g}"{cls}>{escape(_clip(t, n))}</text>' for t, dy, cls, n in
                        ((title, 18, ' font-weight="600"', 34), (second, 34, ' class="dim"', 38), (third, 49, ' class="dim"', 40),
                         (fourth and "set by " + fourth, 65, ' class="driven"', 40)) if t)
        if branch:
            shape = (f'<path class="box" d="M{left + 16:g} {y:g}H{left + settings.chart_render.WIDTH - 16:g}L{left + settings.chart_render.WIDTH:g} {y + settings.chart_render.HEIGHT/2:g}L{left + settings.chart_render.WIDTH - 16:g} {y + settings.chart_render.HEIGHT:g}'
                     f'H{left + 16:g}L{left:g} {y + settings.chart_render.HEIGHT/2:g}Z"/>')
        else:
            shape = (f'<rect class="box" x="{left:g}" y="{y:g}" width="{settings.chart_render.WIDTH}" height="{settings.chart_render.HEIGHT}" rx="6"/>'
                     f'<rect x="{left:g}" y="{y:g}" width="5" height="{settings.chart_render.HEIGHT}" rx="2" fill="var(--{s["category"]})"/>')
        about = (s.get("about") or title) + (f"\nset by {fourth}" if fourth else "")
        out.append(f'<g class="node" tabindex="0" data-step="{i}"><title>{escape(about)}</title>{shape}{lines}</g>')
        above, last = (cx, y + settings.chart_render.HEIGHT), s.get("gives", "")
        y += settings.chart_render.HEIGHT + settings.chart_render.GAP
        if branch:
            total = sum(_frame(b) for b in s["branches"]) + settings.chart_render.BETWEEN*(len(s["branches"]) - 1)
            bx, bottom, frames = cx - total/2, y, []
            head = 26 + 13*max(len(_gate(b)) for b in s["branches"]) # (one height: the branches' first steps line up)
            for b in s["branches"]:
                w = _frame(b)
                mid = bx + w/2
                out.append(f'<path class="edge" marker-end="url(#arrow)" d="M{above[0]:g} {above[1]:g}V{above[1] + 12:g}H{mid:g}V{y:g}"/>')
                inner = []
                inner.append(f'<text x="{bx + settings.chart_render.PAD:g}" y="{y + 18:g}" font-weight="600">branch {escape(b["name"])}</text>')
                for k, t in enumerate(_gate(b)):
                    inner.append(f'<text class="rep" x="{bx + settings.chart_render.PAD:g}" y="{y + 33 + 13*k:g}">{escape(t)}</text>')
                end = _lay(b["steps"], bx + settings.chart_render.PAD, y + head + settings.chart_render.GAP, w - 2*settings.chart_render.PAD, (mid, y + head), inner, boxes, driven) - settings.chart_render.GAP + settings.chart_render.PAD
                frames.append((bx, w, inner))
                bottom = max(bottom, end)
                bx += w + settings.chart_render.BETWEEN
            for fx, w, inner in frames: # (one height for all)
                out.append(f'<rect class="frame" x="{fx:g}" y="{y:g}" width="{w:g}" height="{bottom - y:g}" rx="10"/>')
                out.extend(inner)
            return bottom + settings.chart_render.GAP # (a branch step ends its chain)
    edge(y)
    _terminator(cx, y, f"out: {last.lower()}" if last else "out", out)
    return y + settings.chart_render.END + settings.chart_render.GAP

def _controls_drawn(d, boxes, right):
    """Right-angle lines from each driving step to those it drives: a lane and a colour a driving step"""
    at = {}
    for i, (s, x, y) in enumerate(boxes):
        at.setdefault(s["id"], []).append(i)
    edges = {} # {driver: [driven]}
    for c in d["controls"]:
        for a in at.get(c["from"], ())[:1]:
            for b in at.get(c["to"], ()):
                if a != b and b not in edges.setdefault(a, []):
                    edges[a].append(b)
    lines, most, used, into = [], right, {}, {}
    for k, (a, targets) in enumerate((a, t) for a, t in edges.items() if t):
        _, ax, ay = boxes[a]
        n = used[ax] = used.get(ax, -1) + 1 # (lanes beside one column)
        lane, y1, colour = ax + settings.chart_render.WIDTH + 14 + 9*n, ay + 14 + 7*(n % 4), _LANES[k % len(_LANES)]
        for b in targets:
            _, bx, by = boxes[b]
            m = into[b] = into.get(b, -1) + 1
            y2 = by + 40 + 8*(m % 4)
            if bx == ax: # the same column: back into its right side
                path = f"M{ax + settings.chart_render.WIDTH:g} {y1:g}H{lane:g}V{y2:g}H{bx + settings.chart_render.WIDTH:g}"
            elif ax < bx < lane + settings.chart_render.BETWEEN + settings.chart_render.WIDTH/2: # the next column: into its left side
                path = f"M{ax + settings.chart_render.WIDTH:g} {y1:g}H{lane:g}V{y2:g}H{bx:g}"
            else: # further off: along the gap above it
                path = f"M{ax + settings.chart_render.WIDTH:g} {y1:g}H{lane:g}V{by - 21 - 3*(m % 3):g}H{bx + settings.chart_render.WIDTH - 24 - 9*m:g}V{by:g}"
            lines.append(f'<path class="ctl" style="stroke:var({colour})" marker-end="url(#c{colour[2:]})" d="{path}">'
                         f'<title>{escape(boxes[a][0]["id"])} drives {escape(boxes[b][0]["id"])}</title></path>')
        most = max(most, lane)
    return "".join(lines), most

def _flow(d):
    """(the SVG, the boxes' steps in the order the SVG numbers them)"""
    steps = nested(d["steps"])
    width, out, boxes, driven = _width(steps), [], [], {}
    for c in d["controls"]:
        driven.setdefault(c["to"], {}).setdefault(c["from"], []).append(c["param"])
    cx = 10 + width/2
    _terminator(cx, 10, f"in: {d['steps'][0].get('takes', '').lower() or 'samples'}", out)
    bottom = _lay(steps, 10, 10 + settings.chart_render.END + settings.chart_render.GAP, width, (cx, 10 + settings.chart_render.END), out, boxes, driven)
    lines, right = _controls_drawn(d, boxes, width + 10)
    w, h = int(right + 24), int(bottom)
    marker = lambda i, c: (f'<marker id="{i}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">'
                           f'<path d="M0 0L8 4L0 8z" fill="var({c})"/></marker>')
    markers = marker("arrow", "--dim") + "".join(marker("c" + c[2:], c) for c in _LANES)
    return (f'<svg class="flow" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="flow chart">'
            f'<defs>{markers}</defs>{"".join(out)}{lines}</svg>', [s for s, _, _ in boxes])

def _step_data(d, drawn):
    """What the panel says of each drawn step"""
    where = {id(s): w for s, w in _flat(d["steps"])}
    out = []
    for s in drawn:
        driven = [f"{c['from']}: {c['param']} = {c['value']}" for c in d["controls"] if c["to"] == s["id"]]
        drives = [f"{c['to']}.{c['param']} = {c['value']}" for c in d["controls"] if c["from"] == s["id"]]
        out.append({"title": _split(s) if s["category"] == "branch" else _title(s), "where": where.get(id(s), ""),
                    "about": s.get("about") or s.get("does", ""), "comment": s.get("comment", ""), "operator": s.get("operator", ""),
                    "takes": s.get("takes", ""), "gives": s.get("gives", ""), "spec": s.get("spec", {}), "uses": s.get("uses", []),
                    "message": s.get("message", ""), "memory": size(s["bytes"]) if s.get("bytes") else "", "driven": driven, "drives": drives})
    return out

def _tree_of(d, refs, seen):
    out = ['<ul class="tree">']
    for r in refs:
        e = d["definitions"].get(r, {})
        again = r in seen
        out.append(f"<li>{_chips([r])} <span class='dim'>{escape('(above)' if again and e.get('uses') else e.get('about', ''))}</span>")
        if not again:
            seen.add(r)
            if e.get("uses"):
                out.append(_tree_of(d, e["uses"], seen))
        out.append("</li>")
    return "".join(out) + "</ul>"

def _rows(rows, heads=()):
    head = "<tr>" + "".join(f"<th>{h}</th>" for h in heads) + "</tr>" if heads else ""
    return '<div class="wide"><table>' + head + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>"

def _json(x):
    return json.dumps(x, default=str).replace("<", "\\u003c")

def html(d):
    e = lambda x: escape(str(x))
    out = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           f"<title>{e(d['ref'])}</title><style>{_STYLE}</style></head><body>",
           f"<h1>{e(d['ref'])}</h1><p class='dim'>{e(', '.join(d['tags']))}{' (abstract: load a child)' if d.get('abstract') else ''}</p>",
           f"<p>{e(d['comment'])}</p><p class='dim'>{e(d['standard'])}</p><p class='dim mono'>{e(d['file'])}</p>"]
    if d.get("error"):
        out.append(f"<p>Does not build: {e(d['error'])}</p>")
    for key, label in (("parents", "Extends"), ("children", "Extended by"), ("named_by", "Named by")):
        if d.get(key):
            out.append(f"<p>{label}: {_chips(d[key])}</p>")
    rows = [(e(k), e(v), "") for k, v in needs(d)]
    rows += [(f"<code>{e(p['name'])}</code>", e(_param(p, False)), e(p["comment"])) for p in d["params"]]
    if rows:
        out.append("<h2>Needs</h2>" + _rows(rows))
    if held(d):
        out.append(f"<h2>Memory</h2><p>{e(held(d))}</p>")
    drawn = []
    if d["steps"]:
        svg, boxes = _flow(d)
        drawn = _step_data(d, boxes)
        every = [s for s, _ in _flat(d["steps"]) if s["category"] != "branch"]
        branches = sum(len(s["branches"]) for s, _ in _flat(d["steps"]) if s["category"] == "branch")
        toggles = '<label><input type="checkbox" id="fit"> fit to the page</label>'
        if d["controls"]:
            toggles += ' &nbsp; <label><input type="checkbox" id="nocontrols"> hide controls (dashed: the step that sets another; colors tell them apart)</label>'
        out.append(f"<h2>Flow, in receive order</h2><p class='dim'>{len(every)} steps, {branches} branches, {len(d['controls'])} controls. "
                   f"Select a step for its details.</p><p>{toggles}</p><div class='wide'>{svg}</div>")
        table = [(e(where), f"<code>{e(s['id'])}</code>", e(_title(s)), e(f"{s['takes']} to {s['gives']}" if s.get("takes") else ""),
                  f"<code>{e(', '.join(f'{k}={v}' for k, v in s['settings'].items()))}</code>", e(size(s["bytes"]) if s.get("bytes") else ""),
                  e(s["does"])) for s, where in
                 _flat(d["steps"]) if s["category"] != "branch"]
        out.append("<h2>Steps</h2>" + _rows(table, ("in", "id", "step", "data", "settings", "memory", "what it does")))
    if d["left_out"]:
        out.append("<h2>Left out with these params</h2>" + _rows([(e(s["step"]), e(s["id"]), f"<code>{e(s['when'])}</code>") for s in d["left_out"]]))
    if d["controls"]:
        out.append("<h2>Controls</h2>" + _rows([(f"<code>{e(c['from'])}</code>", f"<code>{e(c['to'])}.{e(c['param'])}</code>",
                   f"<code>{e(c['value'])}</code>", e(", ".join(c["may_load"][:12]))) for c in d["controls"]],
                   ("from", "drives", "value", "may load")))
    if d.get("detect"):
        x = d["detect"]
        out.append("<h2>Found at acquisition</h2>" + _rows([("found", e(", ".join(x["found"]))), ("learned from the signaling",
                   e(", ".join(x["learned"]))), ("accepted when", e(", ".join(f"{k}: {v}" for k, v in x["accept"].items())))]))
    if d["kinds"]:
        out.append("<h2>Messages</h2>" + _rows([(f"<code>{e(k)}</code>", f"step {e(s)}", e(d["capture"].get(k) or "")) for k, s in d["kinds"].items()],
                   ("kind", "from", "captured as")))
    if d.get("parallel"):
        out.append(f"<h2>Parallel</h2><p class='mono'>{e(json.dumps(d['parallel'], default=str))}</p>")
    if d["uses"]:
        out.append(f"<h2>Definitions used</h2><div class='wide'>{_tree_of(d, d['uses'], set())}</div>")
    out.append(f'<div id="panel" hidden></div><script type="application/json" id="defs">{_json(d["definitions"])}</script>'
               f'<script type="application/json" id="steps">{_json(drawn)}</script><script>{_SCRIPT}</script></body></html>\n')
    return "".join(out)
