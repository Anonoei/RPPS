"use strict";
// The profiles: a tree of those there are, grouped by what their link is, and what the one chosen does (rpps.ui.profiles).
// Every name and description is put in as text, never as HTML

(() => {
    const PROFILE = "profile/";
    // what the tree can be grouped by: the link's fields (the server says which), and these two
    const family = p => [[p.name.split("/")[0]]];
    const OWN = {
        family: {label: "family", paths: family},
        tag: {label: "standard", paths: p => p.tags.length ? p.tags.map(t => within(listed.tags, t)) : [[NONE]]},
    };
    const DEFAULT = ["access", "role", "family"], LEVELS = 3, NONE = "not said";

    let listed = null;   // {profiles, link, tags} once the server has said
    let asked = null;    // the listing was asked for and has not come
    let ref = null;      // the definition shown or asked for: "profile/ais/vhf", "crc/crc32_ieee"
    let found = null;    // what the server said of it
    let tab = "overview";
    let refs_ = null;    // the other definitions there are, once the server has said
    let side = "profiles"; // what the tree is of
    let ran = null;      // the profile shown, run on what it transmits: {running} or {said} or {error}
    let other = null;    // the profile compared with: {ref, found} (found: null until the server has said)
    let compare_by = "steps";
    const blank = () => ({kind: "test", text: "", frames: "", fields: "", noise: "low"});
    let form = blank();  // what Try it is to send
    let levels = (() => {
        try {
            const kept = JSON.parse(localStorage.getItem("profile_levels"));
            if (Array.isArray(kept)) return kept.filter(k => typeof k === "string").slice(0, LEVELS);
        } catch { /* nothing kept */ }
        return DEFAULT;
    })();
    const opened = new Set(); // groups of the tree that are open, by their path

    // a value and those it is in, outermost first: mf-tdma -> [tdma, mf-tdma]
    function within(values, v) {
        const path = [v];
        for (let up = values[v]?.in?.[0]; up && !path.includes(up); up = values[up]?.in?.[0]) path.unshift(up);
        return path;
    }
    function grouping(key) {
        if (OWN[key]) return OWN[key];
        const field = listed.link[key];
        if (!field) return null;
        return {label: key, values: field.values,
                paths: p => p.link[key]?.length ? p.link[key].map(v => within(field.values, v)) : [[NONE]]};
    }
    const about_value = (key, v) => text((key === "tag" ? listed.tags[v] : listed.link[key]?.values[v])?.comment);
    const text = comment => Array.isArray(comment) ? comment.join(" ") : comment ?? "";

    // ---- the tree

    function matches(p, words) {
        const all = [p.name, p.comment, p.standard, ...p.tags.flatMap(t => within(listed.tags, t)), ...Object.values(p.link).flat()].join(" ").toLowerCase();
        return words.every(w => all.includes(w));
    }

    function grow(items) {
        const root = {groups: new Map(), leaves: new Map()};
        const using = levels.map(key => [key, grouping(key)]).filter(([, g]) => g);
        const put = (node, p, depth) => {
            if (depth === using.length) { node.leaves.set(p.name, p); return; }
            const [key, g] = using[depth];
            for (const path of g.paths(p)) {
                let at = node;
                for (const v of path) {
                    if (!at.groups.has(v)) at.groups.set(v, {groups: new Map(), leaves: new Map(), key});
                    at = at.groups.get(v);
                }
                put(at, p, depth + 1);
            }
        };
        for (const p of items) put(root, p, 0);
        return root;
    }

    function held(node, into = new Set()) {
        for (const name of node.leaves.keys()) into.add(name);
        for (const g of node.groups.values()) held(g, into);
        return into;
    }

    function branchOf(node, path, all) {
        const out = [];
        // (a value's own kinds first, as stdma in tdma, then what the next level splits it by)
        const own = name => node.groups.get(name).key === node.key;
        const names = [...node.groups.keys()].sort((a, b) => own(b) - own(a) || (a === NONE) - (b === NONE) || a.localeCompare(b));
        for (const name of names) {
            const group = node.groups.get(name), at = [...path, name], id = at.join("\n");
            const d = document.createElement("details"), s = el("summary");
            s.append(el("span", name), el("span", String(held(group).size), "count"));
            s.title = about_value(group.key, name);
            d.append(s);
            // (what is in a group is made when it is first opened: a profile can be under several)
            const fill = () => { if (d.children.length === 1) d.append(...branchOf(group, at, all)); };
            d.addEventListener("toggle", () => {
                if (d.open) fill();
                if (!all) opened[d.open ? "add" : "delete"](id);
            });
            if (all || opened.has(id)) { d.open = true; fill(); }
            out.push(d);
        }
        for (const p of [...node.leaves.values()].sort((a, b) => a.name.localeCompare(b.name))) {
            const b = button("", () => open(PROFILE + p.name));
            b.className = `leaf${PROFILE + p.name === ref ? " chosen" : ""}`;
            b.dataset.ref = PROFILE + p.name;
            b.title = p.about;
            b.append(el("b", p.name), el("small", p.error ? `does not load (${p.error})` : p.about));
            out.push(b);
        }
        return out;
    }

    function tree() {
        const words = $("prof-filter").value.toLowerCase().split(/\s+/).filter(Boolean);
        for (const b of $("prof-kind").children) b.classList.toggle("chosen", b.dataset.side === side);
        $("prof-levels").hidden = side !== "profiles";
        SIDES[side](words);
    }

    function definition_tree(words) {
        if (!refs_) { $("prof-count").textContent = "reading…"; $("prof-tree").replaceChildren(); return; }
        const items = refs_.filter(r => words.every(w => r.toLowerCase().includes(w)));
        $("prof-count").textContent = words.length ? `${items.length} of ${refs_.length} definitions` : `${items.length} definitions`;
        const root = {groups: new Map(), leaves: []};
        for (const r of items) {
            let node = root;
            for (const part of r.split("/").slice(0, -1)) {
                if (!node.groups.has(part)) node.groups.set(part, {groups: new Map(), leaves: []});
                node = node.groups.get(part);
            }
            node.leaves.push(r);
        }
        const size = node => node.leaves.length + [...node.groups.values()].reduce((n, g) => n + size(g), 0);
        const grown = (node, path) => [...[...node.groups].map(([name, group]) => {
            const d = document.createElement("details"), s = el("summary"), id = `def\n${path}/${name}`;
            s.append(el("span", name), el("span", String(size(group)), "count"));
            const fill = () => { if (d.children.length === 1) d.append(...grown(group, `${path}/${name}`)); };
            d.append(s);
            d.addEventListener("toggle", () => {
                if (d.open) fill();
                if (!words.length) opened[d.open ? "add" : "delete"](id);
            });
            if ((words.length && items.length < 300) || opened.has(id)) { d.open = true; fill(); }
            return d;
        }), ...node.leaves.map(r => {
            const b = button("", () => open(r));
            b.className = `leaf${r === ref ? " chosen" : ""}`;
            b.dataset.ref = r;
            b.append(el("b", r.split("/").at(-1)));
            return b;
        })];
        $("prof-tree").replaceChildren(...grown(root, ""));
    }

    function profile_tree(words) {
        if (!listed) return;
        const items = listed.profiles.filter(p => matches(p, words));
        $("prof-count").textContent = words.length ? `${items.length} of ${listed.profiles.length} profiles` : `${items.length} profiles`;
        $("prof-tree").replaceChildren(...branchOf(grow(items), [], words.length > 0));
    }

    const SIDES = {profiles: profile_tree, definitions: definition_tree};
    function load() {
        if (!listed && !asked) { asked = true; shell.send({type: "profiles"}); }
        if (!refs_) shell.send({type: "definitions"});
    }
    function turn(to) {
        side = to;
        tree();
    }

    function choices() {
        const keys = [...Object.keys(listed.link), ...Object.keys(OWN)];
        $("prof-levels").replaceChildren(...Array.from({length: LEVELS}, (_, i) => {
            const row = el("label"), select = el("select");
            select.append(Object.assign(el("option", "—"), {value: ""}),
                          ...keys.map(k => Object.assign(el("option", grouping(k).label), {value: k})));
            select.value = levels[i] ?? "";
            select.title = listed.link[select.value] ? text(listed.link[select.value].comment) : "";
            select.addEventListener("change", () => {
                const next = Array.from($("prof-levels").querySelectorAll("select"), s => s.value);
                levels = [...new Set(next.filter(Boolean))];
                localStorage.setItem("profile_levels", JSON.stringify(levels));
                opened.clear();
                choices();
                tree();
            });
            row.append(el("span", i ? "then by" : "Group by"), select);
            return row;
        }));
    }

    // open the groups over the definition shown, where it is a profile none of the open ones has, and bring it into sight
    let revealing = false;
    function reveal() {
        if (!revealing || !listed) return;
        revealing = false;
        const p = listed.profiles.find(p => PROFILE + p.name === ref);
        if (!p) return;
        $("prof-filter").value = "";
        side = "profiles";
        const path = levels.map(grouping).filter(Boolean).flatMap(g => g.paths(p)[0]);
        path.forEach((_, i) => opened.add(path.slice(0, i + 1).join("\n")));
        tree();
        $("prof-tree").querySelector(".leaf.chosen")?.scrollIntoView({block: "nearest"});
    }

    // ---- what is chosen

    function open(to, push = true) {
        if (to !== ref) {
            ref = to;
            found = null;
            ran = other = null;
            form = blank();
            tab = "overview";
            ask();
            if (push && !drawer.open) shell.save(true);
        }
        for (const b of $("prof-tree").querySelectorAll(".leaf")) b.classList.toggle("chosen", b.dataset.ref === ref);
        paint();
    }
    function ask() {
        if (ref && !found) shell.send({type: "definition", ref});
    }

    const section = (title, ...parts) => {
        const s = el("section");
        s.append(el("h4", title), ...parts);
        return s;
    };
    // a definition's name as a button that shows it (what is no definition's name, "... and 3 more", as text)
    const link_to = (to, label = to) => {
        if (!/^[^\s]+\/[^\s]+/.test(to)) return el("span", label, "muted");
        const b = button(label, () => open(to));
        b.title = text(found?.chart.definitions[to]?.comment);
        return b;
    };
    const refs = (list, to = r => r) => {
        const box = el("div", undefined, "refs");
        box.append(...list.map(r => link_to(to(r), r)));
        return box;
    };
    const table = (heads, rows) => {
        const t = el("table"), head = el("thead"), tr = el("tr"), body = el("tbody");
        tr.append(...heads.map(h => el("th", h)));
        head.append(tr);
        for (const cells of rows) {
            const row = el("tr");
            row.append(...cells.map(c => el("td", c)));
            body.append(row);
        }
        t.append(head, body);
        return t;
    };
    const said = v => typeof v === "string" ? v : JSON.stringify(v) ?? "";

    // what a profile needs of a signal, in words: [label, how its value is said], in the order shown
    const NEEDS = {
        input: ["Takes", v => v],
        channels: ["Channels", v => v.map(f => `${Number((f / 1e6).toFixed(6))} MHz`).join(", ")], // (all its digits: 161.975)
        band: ["Bands", v => v.map(([a, b]) => `${freq(a)} – ${freq(b)}`).join(", ")],
        baud: ["Symbol rate", v => freq(v, "Bd")],
        Fs: ["Sample rate", v => freq(v, "S/s")],
        bw: ["Bandwidth", v => freq(v)],
        min_bw: ["Narrowest", v => freq(v)],
        min_samples: ["At least", v => `${v} samples`],
    };

    // what matters of a profile before reading about it, on one line
    function glance(d) {
        const box = el("div", undefined, "glance"), r = d.requires;
        const chip = (label, value) => { const c = el("span"); c.append(el("small", label), value); box.append(c); };
        if (d.link.access) chip("access", d.link.access.join(", "));
        if (r.baud) chip("rate", freq(r.baud, "Bd"));
        if (r.bw) chip("width", freq(r.bw));
        if (r.band?.length === 1) chip("band", NEEDS.band[1](r.band));
        const steps = d.steps;
        if (steps.length) chip("can", [steps.some(s => s.category === "branch" || s.receive) && "receive",
            steps.some(s => s.category !== "branch" && s.transmit) && "transmit"].filter(Boolean).join(" + ") || "—");
        return box.children.length ? [box] : [];
    }

    // ---- what is easier seen than read

    const NS = "http://www.w3.org/2000/svg";
    const svg = (tag, attrs, ...children) => {
        const e = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
        e.append(...children);
        return e;
    };
    function curve(values) {
        const w = 640, h = 160, lo = Math.min(0, ...values), hi = Math.max(0, ...values), span = hi - lo || 1;
        const y = v => 6 + (hi - v) / span * (h - 12), x = i => i / Math.max(1, values.length - 1) * w;
        return svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot curve"},
            svg("line", {x1: 0, x2: w, y1: y(0), y2: y(0), class: "axis"}),
            svg("polyline", {points: values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ")}));
    }
    const PREVIEWS = {
        points: p => {
            const most = Math.max(...p.points.map(([a, b]) => Math.max(Math.abs(a), Math.abs(b)))) || 1, k = 135 / most;
            const g = svg("svg", {viewBox: "-180 -180 360 360", class: "prof-plot points"},
                svg("line", {x1: -175, x2: 175, y1: 0, y2: 0, class: "axis"}), svg("line", {y1: -175, y2: 175, x1: 0, x2: 0, class: "axis"}));
            for (const [re, im, label] of p.points) {
                g.append(svg("circle", {cx: re * k, cy: -im * k, r: p.points.length > 64 ? 2 : 4}, svg("title", {}, `${label}  (${re.toPrecision(3)}, ${im.toPrecision(3)})`)));
                if (p.points.length <= 32) g.append(svg("text", {x: re * k, y: -im * k - 9}, label));
            }
            return [section(`${p.points.length} points`, g)];
        },
        word: p => [section(`${p.bits.length} bits`, el("code", p.bits, "prof-word")), section("Autocorrelation", curve(p.values))],
        curve: p => [section(`${p.values.length} taps`, curve(p.values))],
        fields: p => [section("Fields, in the order read", table(["", "field", "bits", "present when", "values"],
            p.fields.map(f => [f.part, f.name, f.bits ?? "", f.if, Object.entries(f.values).slice(0, 12).map(([k, v]) => `${k} ${v}`).join(", ")])))],
    };

    function overview(d) {
        const out = [...glance(d)];
        if (found.preview) out.push(...PREVIEWS[found.preview.show](found.preview));
        if (d.comment) out.push(section(ref.startsWith(PROFILE) ? "What it is" : "What this is", el("p", text(d.comment))));
        const link = Object.entries(d.link).filter(([k]) => k !== "pairs");
        if (link.length) {
            const dl = el("dl");
            for (const [field, values] of link) {
                const dd = el("dd");
                values.forEach(v => {
                    const line = el("div", v), why = listed && about_value(field, v);
                    if (why) line.append(el("small", ` — ${why}`));
                    dd.append(line);
                });
                dl.append(el("dt", field), dd);
            }
            out.push(section("Link", dl));
        }
        if (d.link.pairs?.length) out.push(section("The other direction", refs(d.link.pairs, n => PROFILE + n)));
        const needs = Object.entries(NEEDS).filter(([k]) => d.requires[k] !== undefined);
        if (needs.length) {
            const dl = el("dl");
            for (const [k, [label, say]] of needs) dl.append(el("dt", label), el("dd", say(d.requires[k])));
            out.push(section("Needs", dl));
        }
        if (d.params.length) out.push(section("Parameters", table(["name", "default", "may be", ""],
            d.params.map(p => [p.name, said(p.default), p.choices ? p.choices.map(said).join(", ") : p.type ?? "", text(p.comment)]))));
        const kinds = Array.isArray(d.kinds) ? d.kinds : Object.keys(d.kinds);
        if (kinds.length) out.push(section("Messages it gives", el("p", kinds.join(", "))));
        if (d.standard) out.push(section("Standard", el("p", d.standard)));
        if (d.tags.length) {
            const row = el("div", undefined, "tags-row");
            row.append(...d.tags.map(t => el("span", t, "tag info")));
            out.push(section("Tags", row));
        }
        if (d.uses.length) out.push(section("Uses", refs(d.uses)));
        if (d.parents.length) out.push(section("Extends", refs(d.parents)));
        if (d.children.length) out.push(section("Extended by", refs(d.children)));
        if (d.named_by.length) out.push(section("Used by", refs(d.named_by)));
        return out;
    }

    // where in a chain the data is: what it is called, and the stage it is colored as
    const REPS = {
        SAMPLES: ["samples", "samples"], SYMBOLS: ["symbols", "symbols"], CHANNEL: ["channel bits", "bits"],
        DATA: ["data bits", "bits"], PACKETS: ["messages", "messages"],
    };
    const rep = name => REPS[name]?.[0] ?? name.toLowerCase();

    function step(s) {
        const box = el("details", undefined, "prof-step"), head = el("summary"), what = el("span", s.id === s.kind ? s.category : `${s.category} ${s.kind}`, "tag");
        box.dataset.cat = what.dataset.cat = s.category;
        head.append(el("b", s.id), what);
        if (s.takes && s.gives && s.takes !== s.gives) head.append(el("span", `→ ${rep(s.gives)}`, "badge"));
        if (s.receive !== s.transmit) head.append(el("span", s.receive ? "receive only" : "transmit only", "badge picked"));
        head.append(el("span", s.does, "does"));
        box.append(head);
        if (s.about && s.about !== s.does) box.append(el("p", s.about));
        if (s.comment) box.append(el("p", s.comment));
        box.append(el("pre", JSON.stringify(s.spec, null, 1)));
        if (s.uses.length) box.append(refs(s.uses));
        return box;
    }

    // ---- a chain: steps as bands, one for each run of them that takes the same thing, and branches as a tree

    // the items of a frame a branch is given, in words
    function items(take, of) {
        if (!take) return "";
        if (take.step) return `the items ${take.step} signals`;
        const ranges = take.ranges ?? take, at = v => v === null ? "end" : said(v?.calc ?? v);
        if (!Array.isArray(ranges) || !ranges.every(r => Array.isArray(r) && r.length === 2)) return said(take);
        const spans = ranges.map(([a, b]) => `${at(a)}–${at(b)}`);
        const shown = spans.length > 3 ? `${spans.slice(0, 2).join(", ")} … ${spans.at(-1)} (${spans.length} parts)` : spans.join(", ");
        return `${of} ${shown}${take.unit ? `, in groups of ${take.unit}` : ""}`;
    }

    function fork(s, of) {
        const box = el("div", undefined, "fork"), head = el("div", undefined, "fork-head");
        head.append(el("strong", s.branches.length === 1 ? "1 branch" : `${s.branches.length} branches`), el("span", s.id, "muted"));
        const all = (label, open) => button(label, () => box.querySelectorAll("details.prof-branch").forEach(d => { d.open = open; }));
        head.append(all("Expand all", true), all("Collapse all", false));
        const under = above => {
            const list = el("ul", undefined, "tree");
            for (const b of s.branches.filter(b => b.under === above)) {
                const li = el("li"), d = el("details", undefined, "prof-branch"), sum = el("summary");
                sum.append(el("span", b.if ? `if ${b.if}` : "always", b.if ? "when" : "when always"), el("b", b.name));
                const taken = items(b.items, of);
                if (taken) sum.append(el("span", taken, "muted"));
                sum.append(el("span", b.steps.map(x => x.id).join(" → "), "path"));
                d.append(sum, ...bands(b.steps, of));
                li.append(d);
                const below = under(b.name);
                if (below.children.length) li.append(below);
                list.append(li);
            }
            return list;
        };
        box.append(head, under(""));
        return box;
    }

    function bands(steps, before = "") {
        const out = [];
        let band = null, of = null, gives = before;
        for (const s of steps) {
            if (s.category === "branch") {
                out.push(fork(s, gives));
                band = null;
                continue;
            }
            if (!band || of !== s.takes) {
                of = s.takes;
                band = el("div", undefined, "band");
                band.dataset.stage = REPS[of]?.[1] ?? "";
                const head = el("div", undefined, "band-head");
                head.append(el("strong", rep(of || "input")));
                band.append(head);
                out.push(band);
            }
            band.append(step(s));
            gives = s.gives ? rep(s.gives) : gives;
        }
        return out;
    }

    function chain(d) {
        const out = [], box = el("div", undefined, "chain");
        box.append(...bands(d.steps));
        out.push(section("Steps, in receive order", box));
        if (d.left_out.length) out.push(section("Left out with the default parameters",
            table(["step", "it is in when"], d.left_out.map(s => [s.id || s.step, said(s.when)]))));
        if (d.controls.length) out.push(section("What a frame sets as it is read",
            table(["from", "sets", "to"], d.controls.map(c => [c.from, `${c.to}.${c.param}`, c.value]))));
        return out;
    }

    const source = () => [section("As written", code.view(found.source))];

    // ---- the profile on what it transmits: its test data, or data typed here

    const KINDS = {test: "the profile's test data", text: "text", hex: "hex bytes"};
    const NOISES = {none: "none", low: "a little", some: "some", high: "a lot", heavy: "heavy"};
    function fields_of(text) {
        const out = {};
        for (const line of text.split(/[\n,]/).map(t => t.trim()).filter(Boolean)) {
            const at = line.indexOf("=");
            if (at < 1) throw new Error(`header fields: name=value, not “${line}”`);
            out[line.slice(0, at).trim()] = line.slice(at + 1).trim();
        }
        return out;
    }
    function run() {
        let fields;
        try {
            fields = fields_of(form.fields);
        } catch (e) {
            ran = {error: e.message};
            paint();
            return;
        }
        if (form.kind !== "test" && !form.text) { ran = {error: "type the data to send, or choose the profile's test data"}; paint(); return; }
        ran = {running: true};
        shell.send({type: "try", ref, kind: form.kind, text: form.kind === "test" ? "" : form.text, frames: form.frames, fields, noise: form.noise});
        paint();
    }
    function sending() {
        const box = el("form", undefined, "try-form");
        const row = (label, input, key) => {
            const l = el("label");
            input.value = form[key];
            input.addEventListener("input", () => { form[key] = input.value; });
            l.append(el("span", label), input);
            box.append(l);
            return l;
        };
        const choice = options => {
            const s = el("select");
            s.append(...Object.entries(options).map(([value, label]) => Object.assign(el("option", label), {value})));
            return s;
        };
        const kind = choice(KINDS);
        row("Send", kind, "kind");
        const data = el("textarea");
        data.rows = 3;
        data.spellcheck = false;
        const typed = row("Data", data, "text");
        const show = () => {
            typed.hidden = kind.value === "test";
            data.placeholder = kind.value === "hex" ? "de ad be ef …" : "what each frame carries";
        };
        kind.addEventListener("input", show);
        show();
        const frames = el("input");
        frames.type = "number";
        frames.min = 1;
        frames.placeholder = "the profile's";
        row("Frames", frames, "frames");
        row("Noise", choice(NOISES), "noise");
        const fields = el("input");
        fields.placeholder = "optional: name=value, name=value";
        fields.spellcheck = false;
        row("Header fields", fields, "fields");
        const go = el("button", ran?.said ? "Run again" : "▶ Run it", "primary");
        go.disabled = !!ran?.running;
        box.append(go);
        box.addEventListener("submit", e => { e.preventDefault(); run(); });
        return box;
    }
    function trial() {
        const intro = el("p", "Transmits through the profile, adds noise, and runs the profile's receiver on that one step at a time: what each step gave, and what came out at the end.");
        const out = [section("Try it", intro, sending())];
        if (ran?.running) out.push(el("p", "running… most take a few seconds", "muted"));
        if (ran?.error) out.push(section("It could not be run", el("p", ran.error, "warning")));
        const t = ran?.said;
        if (!t) return out;
        const total = Object.values(t.messages).reduce((n, [, ok]) => n + ok, 0);
        out.push(el("p", t.first_empty ? `Nothing came out of “${t.first_empty}”.` : total ? `It received ${total} message${total === 1 ? "" : "s"}${t.sent ? "" : " of its own"}.` : "Every step ran; no messages came out.",
                    `verdict ${t.first_empty ? "bad" : "good"}`));
        if (t.why.length) out.push(...t.why.map(line => el("p", line, "muted")));
        const rows = el("ol", undefined, "trace"), most = Math.max(1, ...t.rows.map(r => r.items ?? 0));
        for (const r of t.rows) {
            const li = el("li", undefined, r.id === t.first_empty ? "empty" : ""), bar = el("i");
            bar.style.width = `${r.items ? Math.max(1.5, 100 * Math.log1p(r.items) / Math.log1p(most)) : 0}%`;
            const track = el("span", undefined, "track");
            track.append(bar);
            li.dataset.cat = r.kind.split(" ")[0];
            li.append(el("b", r.id), el("span", r.kind, "muted"), track, el("span", r.items === null ? "" : `${r.items.toLocaleString()} ${r.unit}`), el("small", r.note, "muted"));
            rows.append(li);
        }
        out.push(section("Step by step", rows));
        for (const [kind, shown] of Object.entries(t.shown)) {
            const [n, ok] = t.messages[kind] ?? [shown.length, shown.length];
            const list = el("div", undefined, "prof-messages");
            shown.forEach((m, i) => {
                const d = el("details"), head = el("summary", `${m.crc_ok === false ? "✗" : "✓"}  ${kind} ${i + 1}  `);
                if (t.sent && m.payload !== undefined) {
                    const same = m.payload === t.sent;
                    head.append(el("span", same ? "same as sent" : m.payload.startsWith(t.sent) ? "what was sent, then more" : "differs from what was sent", `tag ${same ? "ok" : "info"}`));
                }
                d.append(head, ...(frames.has(m) ? [frames.opener(m, ref.slice(PROFILE.length))] : []), el("pre", JSON.stringify(m, null, 2)));
                list.append(d);
            });
            out.push(section(`${kind}: ${n} received, ${ok} passed`, list));
        }
        return out;
    }

    // ---- two profiles side by side, as a diff

    function choose_other() {
        const box = el("form", undefined, "ask"), name = el("input"), names = el("datalist"), go = el("button", "Compare");
        names.id = "prof-others";
        names.append(...listed.profiles.map(p => Object.assign(el("option"), {value: p.name})));
        name.setAttribute("list", names.id);
        name.placeholder = "the other profile, as dvbs2/normal";
        name.required = true;
        go.className = "primary";
        box.append(el("label", `Compare ${ref.slice(PROFILE.length)} with`), name, names, go);
        box.addEventListener("submit", e => {
            e.preventDefault();
            other = {ref: PROFILE + name.value.trim(), found: null, swapped: false};
            shell.send({type: "definition", ref: other.ref});
            tab = "compare";
            sheet.close();
            paint();
        });
        sheet.show("Compare profiles", box);
        name.focus();
    }

    const lines_of = object => Object.entries(object).map(([k, v]) => `${k}: ${v}`);
    function steps_of(steps, depth = 0) {
        const pad = "    ".repeat(depth);
        return steps.flatMap(s => s.category === "branch"
            ? [`${pad}branch`, ...s.branches.flatMap(b => [`${pad}  [${b.name}]`, ...steps_of(b.steps, depth + 1)])]
            : [`${pad}${s.id}  (${s.id === s.kind ? s.category : `${s.category} ${s.kind}`})`,
               ...Object.entries(s.spec ?? {}).filter(([k]) => k !== "id" && k !== s.category).map(([k, v]) => `${pad}    "${k}": ${JSON.stringify(v)}`)]);
    }
    const COMPARED = {
        steps: {label: "Steps", text: x => steps_of(x.chart.steps).join("\n")},
        facts: {label: "Link and needs", text: x => [
            "link", ...lines_of(Object.fromEntries(Object.entries(x.chart.link).map(([k, v]) => [k, v.join(", ")]))).map(t => `    ${t}`),
            "needs", ...lines_of(Object.fromEntries(Object.entries(NEEDS).filter(([k]) => x.chart.requires[k] !== undefined).map(([k, [label, say]]) => [label, say(x.chart.requires[k])]))).map(t => `    ${t}`),
            "parameters", ...lines_of(Object.fromEntries(x.chart.params.map(p => [p.name, said(p.default)]))).map(t => `    ${t}`)].join("\n")},
        source: {label: "Source", text: x => x.source},
    };
    function compared() {
        if (!other.found) return [el("p", other.error ?? "reading…", other.error ? "warning" : "muted")];
        const pair = other.swapped ? [other.found, found] : [found, other.found];
        const bar = el("div", undefined, "diff-bar"), modes = el("div", undefined, "segments");
        for (const [key, of] of Object.entries(COMPARED)) {
            const b = button(of.label, () => { compare_by = key; paint(); });
            b.classList.toggle("chosen", key === compare_by);
            modes.append(b);
        }
        const d = code.diff(...pair.map(COMPARED[compare_by].text));
        const swap = button("⇄ Swap", () => { other.swapped = !other.swapped; paint(); });
        swap.title = "the other profile on the left";
        bar.append(modes, swap, el("span", `−${d.removed}`, "tag diff-removed"), el("span", `+${d.added}`, "tag diff-added"));
        const names = el("div", undefined, "diff-names");
        names.append(...pair.map(x => link_to(x.ref, x.ref.slice(PROFILE.length))));
        return [bar, names, d.added || d.removed ? d.node : el("p", "No difference here.", "muted")];
    }

    // ---- a profile of one's own, from the one shown

    function new_from() {
        const form = el("form", undefined, "ask"), name = el("input"), go = el("button", "Create"), why = el("p", "", "warning");
        name.placeholder = "family/mode, as mine/ais";
        name.required = true;
        go.className = "primary";
        form.append(el("label", `A profile of your own that starts as ${ref.slice(PROFILE.length)}. It extends it, so you add only what differs.`), name, go, why);
        form.addEventListener("submit", e => {
            e.preventDefault();
            why.textContent = "";
            shell.send({type: "new_profile", ref, name: name.value.trim()});
        });
        sheet.show("New profile from this", form);
        name.focus();
    }

    // the tabs of a definition: label, whether it has one, what it shows
    const TABS = {
        overview: {label: "Overview", has: () => true, show: overview},
        chain: {label: "Chain", has: d => d.steps.length > 0, show: chain},
        try: {label: "Try it", has: d => ref.startsWith(PROFILE) && d.steps.length > 0, show: trial},
        compare: {label: "Compare", has: () => !!other, show: compared},
        source: {label: "Source", has: () => true, show: source},
    };

    function paint() {
        const profile = !!ref?.startsWith(PROFILE), d = found?.chart;
        $("prof-empty").hidden = !!ref;
        $("prof-head").hidden = !ref;
        $("prof-actions").hidden = !profile || !d || d.abstract;
        $("prof-name").textContent = profile ? ref.slice(PROFILE.length) : ref ?? "";
        $("prof-standard").textContent = d?.standard ?? "";
        const bench = shell.part("workbench").opened();
        $("prof-workbench").disabled = !bench;
        $("prof-workbench").title = bench ? "this profile's chain, on the file open in the Workbench" : "open a file in the Workbench first";
        $("prof-generator").title = "make a signal with this profile";
        if (!d) { $("prof-tabs").replaceChildren(); $("prof-body").replaceChildren(); return; }
        if (!TABS[tab].has(d)) tab = "overview";
        $("prof-tabs").replaceChildren(...Object.entries(TABS).filter(([, t]) => t.has(d)).map(([key, t]) => {
            const b = button(t.label, () => { tab = key; paint(); });
            b.classList.toggle("chosen", key === tab);
            return b;
        }));
        const body = TABS[tab].show(d);
        if (d.error) body.unshift(section("It does not load", el("p", d.error, "warning")));
        $("prof-body").replaceChildren(...body);
        $("prof-body").scrollTop = 0;
    }

    $("prof-filter").addEventListener("input", tree);
    $("prof-kind").addEventListener("click", e => { if (e.target.dataset.side) turn(e.target.dataset.side); });
    $("prof-compare").addEventListener("click", choose_other);
    $("prof-new").addEventListener("click", new_from);
    $("prof-workbench").addEventListener("click", () => {
        drawer.close();
        $("profile").value = ref.slice(PROFILE.length);
        shell.go("workbench");
        $("from").requestSubmit();
    });
    $("prof-generator").addEventListener("click", () => {
        drawer.close();
        $("gen-profile").value = ref.slice(PROFILE.length);
        shell.go("generator");
        $("gen-profile").dispatchEvent(new Event("change"));
    });

    const HEARD = {
        state() {},
        profiles(msg) {
            listed = msg;
            asked = false;
            choices();
            tree();
            reveal();
            paint();
            palette.refresh();
        },
        definitions(msg) {
            refs_ = msg.refs;
            tree();
            palette.refresh();
        },
        tried(msg) {
            if (msg.ref !== ref) return;
            ran = {said: msg};
            paint();
        },
        created(msg) {
            sheet.close();
            listed = null;
            asked = false;
            load();
            about(msg.name);
        },
        frame: msg => frames.heard(msg),
        near: msg => shell.part("monitor").near(msg),
        definition(msg) {
            if (other && msg.ref === other.ref) { other.found = msg; paint(); return; }
            if (msg.ref !== ref) return; // (another was chosen since)
            found = msg;
            $("prof-said").textContent = "";
            paint();
        },
        error(msg) {
            const WHERE = {
                frame: () => frames.heard(msg),
                near: () => shell.part("monitor").near(msg),
                try: () => { if (msg.ref === ref) { ran = {error: msg.text}; paint(); } },
                new_profile: () => sheet.show("New profile from this", el("p", msg.text, "warning"), button("Try another name", new_from)),
            };
            if (WHERE[msg.asked]) { WHERE[msg.asked](); return; }
            if (other && msg.ref === other.ref) { other.error = msg.text; paint(); return; }
            if (msg.ref && msg.ref !== ref) return;
            asked = false;
            $("prof-said").textContent = msg.text;
        },
    };

    // over another view the profile's page opens as a panel beside it: the same page, moved into the panel until it closes
    const drawer = el("dialog", undefined, "drawer"), bar = el("header");
    const full = button("Open as a page", () => {
        drawer.close();
        page();
        shell.save(true);
    });
    bar.append(full, button("✕", () => drawer.close()));
    bar.lastChild.title = "close (Esc)";
    drawer.append(bar);
    document.body.append(drawer);
    drawer.addEventListener("click", e => { if (e.target === drawer) drawer.close(); });
    let home = null;
    drawer.addEventListener("close", () => {
        home?.append($("prof-main"));
        home = null;
    });
    function page() {
        shell.go("profiles");
        revealing = true;
        reveal();
    }
    function about(name) {
        $("prof-said").textContent = "";
        load();
        if (!shell.is("profiles") && !drawer.open) {
            home = $("prof-main").parentElement;
            drawer.append($("prof-main"));
            drawer.showModal();
        }
        open(PROFILE + name);
        revealing = true;
        reveal();
    }

    const linked = query => query.profile ? PROFILE + query.profile : query.definition || null;

    shell.view("profiles", {
        handle: msg => HEARD[msg.type]?.(msg),
        link: () => ({query: !ref ? {} : ref.startsWith(PROFILE) ? {profile: ref.slice(PROFILE.length)} : {definition: ref}}),
        reopen() { asked = false; },
        lost() {},
        shown() {
            $("folder").textContent = "";
            if (!ref && (ref = linked(shell.opened.query))) revealing = true;
            load();
            reveal();
            ask();
            paint();
        },
        popped(query) {
            const to = linked(query);
            if (to && to !== ref) open(to, false);
        },
        // show what profile `name` does, from anywhere in the page
        about,
        definition(to) {
            shell.go("profiles");
            side = "definitions";
            open(to);
            tree();
        },
        load,
        index: () => ({profiles: listed?.profiles ?? [], definitions: refs_ ?? []}),
    });
})();
