"""A charted definition (rpps.profile._chart) as a terminal tree, a Mermaid flowchart and a page"""
import json
import re
import textwrap
from html import escape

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
        out.append(("from the centre frequency", ", ".join(r["from_cf"])))
    return out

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
        wrap(f"found at acquisition: {', '.join(x['found'])}" + (f"; learned from the signalling: {', '.join(x['learned'])}" if x["learned"] else ""),
             "    ", "  ")
    if d["steps"]:
        head("Steps (receive order)")
        _tree(d, d["steps"], "  ", out, wrap)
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
            out.append(f"{pad}{tee}branch {s['id']}" + (f"  (frames of {s['frame']} items)" if isinstance(s.get("frame"), int) else ""))
            for j, b in enumerate(s["branches"]):
                end = j == len(s["branches"]) - 1
                inner = pad + bar + ("   " if end else "│  ")
                out.append(f"{pad}{bar}{'└─ ' if end else '├─ '}[{b['name']}]")
                if b["select"]:
                    wrap("frames where " + b["select"], inner + "    ", inner + "  ")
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
                fork = node(_label(f"branch {s['id']}"), ("{{", "}}"))
                out.append(f"  {prev} --> {fork}")
                nodes[s["id"]] = fork
                for b in s["branches"]:
                    out.append(f'  subgraph b_{n[0]}_{len(out)}["{_label(b["name"])}"]')
                    out.append("    direction TB")
                    gate = _label(b["select"] and "where " + b["select"], b["take"] and "takes " + b["take"])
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
    chain(d["steps"], prev)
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
  --signal:#8a6d1d; --sync:#2f6f6a; --wave:#3a5ba0; --symbol:#6c4a9e; --code:#9e3d54; --link:#3f7a3a; --grid:#3a5ba0; --branch:#5f6670 }
@media (prefers-color-scheme: dark) { :root { --bg:#16181b; --ink:#e6e7e9; --dim:#9aa2ad; --line:#3a3f47; --card:#1f2226; --accent:#7cc4bd;
  --signal:#d9b45a; --sync:#7cc4bd; --wave:#8fb0f0; --symbol:#bb9cea; --code:#ee8ea4; --link:#93cf8c; --grid:#8fb0f0; --branch:#9aa2ad } }
body { margin:0; padding:24px; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, sans-serif }
h1 { font-size:22px; margin:0 0 4px } h2 { font-size:15px; margin:28px 0 8px; color:var(--accent) }
p { margin:4px 0; max-width:90ch } .dim { color:var(--dim) } code, .mono { font-family:ui-monospace, monospace; font-size:12.5px }
table { border-collapse:collapse } td { padding:3px 14px 3px 0; vertical-align:top; border-bottom:1px solid var(--line) }
.wide { overflow-x:auto; padding-bottom:8px }
.chain { display:flex; flex-direction:column; align-items:stretch; width:300px; flex:none }
.chain > * + * { margin-top:18px; position:relative }
.chain > * + *::before { content:""; position:absolute; left:50%; top:-18px; height:18px; border-left:2px solid var(--line) }
.step { background:var(--card); border:1px solid var(--line); border-left:5px solid var(--c); border-radius:6px; padding:8px 10px }
.step b { color:var(--c) } .chip { display:inline-block; margin:4px 4px 0 0; padding:1px 7px; border:1px solid var(--line);
  border-radius:10px; background:none; color:inherit; cursor:pointer; font:12px ui-monospace, monospace; text-align:left; overflow-wrap:anywhere }
.chip:hover, .chip:focus-visible { border-color:var(--accent) }
.fork { display:flex; flex-direction:column; align-items:center }
.fork > .step { width:300px; box-sizing:border-box }
.branches { display:flex; gap:16px; align-items:flex-start; border-top:2px solid var(--line); margin-top:18px; padding-top:12px }
.branches summary { cursor:pointer; font-weight:600; margin-bottom:6px } .branches details > p { width:300px; overflow-wrap:anywhere }
.branches .chain { margin-top:8px }
#panel { position:fixed; right:16px; bottom:16px; width:min(520px, calc(100vw - 32px)); max-height:70vh; overflow:auto; background:var(--card);
  border:2px solid var(--accent); border-radius:8px; padding:12px 14px; box-shadow:0 8px 30px rgb(0 0 0 / .3) }
#panel[hidden] { display:none }
"""

_SCRIPT = """
const defs = JSON.parse(document.getElementById('defs').textContent), panel = document.getElementById('panel');
function chip(ref) { const b = document.createElement('button'); b.className = 'chip'; b.dataset.ref = ref; b.textContent = ref; return b }
function line(text, cls) { const p = document.createElement('p'); p.textContent = text; if (cls) p.className = cls; return p }
document.addEventListener('click', e => {
  const ref = e.target.dataset && e.target.dataset.ref;
  if (ref === undefined) { if (!panel.contains(e.target) || e.target.id === 'close') panel.hidden = true; return }
  const d = defs[ref] || {}, close = document.createElement('button');
  close.id = 'close'; close.className = 'chip'; close.textContent = 'close';
  const h = document.createElement('p'); h.append(Object.assign(document.createElement('b'), {textContent: ref}), ' ', close);
  panel.replaceChildren(h, line(d.comment || 'No description.'), line(d.standard || '', 'dim'), line(d.file || '', 'dim mono'));
  if (d.uses && d.uses.length) { const u = line('uses '); d.uses.forEach(r => u.append(chip(r))); panel.append(u) }
  panel.hidden = false });
document.addEventListener('keydown', e => { if (e.key === 'Escape') panel.hidden = true });
"""

def _chips(refs):
    return "".join(f'<button class="chip" data-ref="{escape(r)}">{escape(r)}</button>' for r in refs)

def _html_chain(steps):
    out = ['<div class="chain">']
    for s in steps:
        if s["category"] == "branch":
            continue
        out.append(f'<div class="step" style="--c:var(--{s["category"]})"><b>{escape(_title(s))}</b>'
                   + (f'<div class="dim">{escape(s["does"])}</div>' if s["does"] else "")
                   + (f'<div class="mono dim">{escape(", ".join(f"{k}={v}" for k, v in s["settings"].items()))}</div>' if s["settings"] else "")
                   + (f"<div>-&gt; {escape(s['message'])} messages</div>" if s.get("message") else "")
                   + f"<div>{_chips(s['uses'])}</div></div>")
    out.append("</div>")
    return "".join(out)

def _html_steps(steps):
    trunk = [s for s in steps if s["category"] != "branch"]
    out = _html_chain(trunk) if trunk else ""
    for s in steps:
        if s["category"] != "branch":
            continue
        cols = []
        for b in s["branches"]:
            gate = "".join(f'<p class="dim mono">{escape(x)}</p>' for x in (b["select"] and "frames where " + b["select"], b["take"] and "takes " + b["take"]) if x)
            cols.append(f"<details open><summary>{escape(b['name'])}</summary>{gate}{_html_steps(b['steps'])}</details>")
        out += (f'<div class="fork" style="align-items:flex-start"><div class="step" style="--c:var(--branch); margin-top:18px">'
                f'<b>branch {escape(s["id"])}</b></div><div class="branches">{"".join(cols)}</div></div>')
    return out

def _rows(rows):
    return '<div class="wide"><table>' + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>"

def html(d):
    e = lambda x: escape(str(x))
    out = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           f"<title>{e(d['ref'])}</title><style>{_STYLE}</style></head><body>",
           f"<h1>{e(d['ref'])}</h1><p class='dim'>{e(', '.join(d['tags']))}</p><p>{e(d['comment'])}</p>",
           f"<p class='dim'>{e(d['standard'])}</p><p class='dim mono'>{e(d['file'])}</p>"]
    if d.get("error"):
        out.append(f"<p>Does not build: {e(d['error'])}</p>")
    for key, label in (("parents", "Extends"), ("children", "Extended by"), ("named_by", "Named by")):
        if d.get(key):
            out.append(f"<p>{label}: {_chips(d[key])}</p>")
    rows = [(e(k), e(v)) for k, v in needs(d)]
    rows += [(f"<code>{e(p['name'])}</code>", e(_param(p, False)), e(p["comment"])) for p in d["params"]]
    if rows:
        out.append("<h2>Needs</h2>" + _rows(rows))
    if d["steps"]:
        out.append(f'<h2>Steps, in receive order</h2><div class="wide">{_html_steps(d["steps"])}</div>')
    if d["left_out"]:
        out.append("<h2>Left out with these params</h2>" + _rows([(e(s["step"]), e(s["id"]), f"<code>{e(s['when'])}</code>") for s in d["left_out"]]))
    if d["controls"]:
        out.append("<h2>Controls</h2>" + _rows([(f"<code>{e(c['from'])}</code>", f"<code>{e(c['to'])}.{e(c['param'])}</code>",
                   f"<code>{e(c['value'])}</code>", e(", ".join(c["may_load"][:12]))) for c in d["controls"]]))
    if d["kinds"]:
        out.append("<h2>Messages</h2>" + _rows([(f"<code>{e(k)}</code>", f"step {e(s)}", e(d["capture"].get(k) or "")) for k, s in d["kinds"].items()]))
    if d["uses"]:
        out.append(f"<h2>Definitions used</h2><p>{_chips(d['uses'])}</p>")
    data = json.dumps(d["definitions"], default=str).replace("<", "\\u003c")
    out.append(f'<div id="panel" hidden></div><script type="application/json" id="defs">{data}</script><script>{_SCRIPT}</script></body></html>\n')
    return "".join(out)
