"use strict";
// The profiles: a tree of those there are, grouped by what their link is, and what the one chosen does (rpps.ui.profiles).
// Every name and description is put in as text, never as HTML

(() => {
    const {lines, frequency_bands, svg, ticks, chart, curve, response, bars, scatter, carriers, register, ldpc, ldpc_checks, histogram, trellis, field_strips, eye, spectrum, cells, frame_strip, when, blocks, points} = charts;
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
    let sources = null;  // the files of the definition shown, once the server has said: {ref, files, left_out}
    let sourcing = null; // the ref they were asked for
    let source_file = 0, source_how = "written", source_find = "";
    let form = blank();  // what Try it is to send
    let levels = (() => {
        try {
            const kept = JSON.parse(localStorage.getItem("profile_levels"));
            if (Array.isArray(kept)) return kept.filter(k => typeof k === "string").slice(0, LEVELS);
        } catch { /* nothing kept */ }
        return DEFAULT;
    })();
    const opened = new Set(); // groups of the tree that are open, by their path
    // what the definitions are narrowed to (kept): the kind (the first part of a name), a folder of it, and whether they are listed flat
    const kept_defs = (() => { try { return JSON.parse(localStorage.getItem("definition_filter")) ?? {}; } catch { return {}; } })();
    let def_kind = typeof kept_defs.kind === "string" ? kept_defs.kind : "", def_folder = typeof kept_defs.folder === "string" ? kept_defs.folder : "", def_flat = !!kept_defs.flat;
    const def_parts = r => { const p = r.split("/"); return {kind: p[0], folder: p.slice(1, -1).join("/"), name: p.at(-1)}; };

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
        $("defs-levels").hidden = side !== "definitions";
        $("prof-filter").placeholder = side === "definitions" ? "find: qpsk, crc16, rrc…" : "find: gmsk, maritime, M.1371…";
        if (side === "definitions" && !$("defs-levels").children.length) definition_levels();
        SIDES[side](words);
    }

    // the kinds there are, and the folders of the one chosen, with how many each holds: the choices of the Definitions side
    function definition_levels() {
        const box = $("defs-levels");
        if (!refs_) { box.replaceChildren(); return; }
        const count = (list, key) => { const m = new Map(); for (const r of list) { const k = key(def_parts(r)); m.set(k, (m.get(k) ?? 0) + 1); } return m; };
        const kinds = count(refs_, p => p.kind);
        if (def_kind && !kinds.has(def_kind)) def_kind = def_folder = "";
        const folders = def_kind ? count(refs_.filter(r => def_parts(r).kind === def_kind), p => p.folder) : new Map();
        folders.delete("");
        if (def_folder && !folders.has(def_folder)) def_folder = "";
        const keep = () => localStorage.setItem("definition_filter", JSON.stringify({kind: def_kind, folder: def_folder, flat: def_flat}));
        const menu = (label, title, value, options, change) => {
            const row = el("label"), select = el("select");
            select.title = title;
            select.append(...options.map(([v, text]) => Object.assign(el("option", text), {value: v})));
            select.value = value;
            select.addEventListener("change", () => { change(select.value); keep(); opened.clear(); definition_levels(); tree(); });
            row.append(el("span", label), select);
            return row;
        };
        const rows = [menu("Kind", "what the definition is: a constellation, a code, a pulse…", def_kind,
                           [["", `all ${refs_.length}`], ...[...kinds].sort().map(([k, n]) => [k, `${k} (${n})`])], v => { def_kind = v; def_folder = ""; })];
        if (folders.size) rows.push(menu("Folder", `the folders of ${def_kind}`, def_folder,
                           [["", "all"], ...[...folders].sort().map(([k, n]) => [k, `${k} (${n})`])], v => { def_folder = v; }));
        const flat = el("label"), box_ = el("input");
        box_.type = "checkbox";
        box_.checked = def_flat;
        box_.addEventListener("change", () => { def_flat = box_.checked; keep(); tree(); });
        flat.title = "one list of the names, by their whole path, instead of folders";
        flat.append(box_, " as a list");
        box.replaceChildren(...rows, flat);
    }

    function definition_tree(words) {
        if (!refs_) { $("prof-count").textContent = "reading…"; $("prof-tree").replaceChildren(); return; }
        const items = refs_.filter(r => {
            const p = def_parts(r);
            return (!def_kind || p.kind === def_kind) && (!def_folder || p.folder === def_folder) && words.every(w => r.toLowerCase().includes(w));
        });
        const narrowed = words.length || def_kind || def_folder;
        $("prof-count").textContent = narrowed ? `${items.length} of ${refs_.length} definitions` : `${items.length} definitions`;
        const leaf = (r, whole) => {
            const b = button("", () => open(r));
            b.className = `leaf${r === ref ? " chosen" : ""}`;
            b.dataset.ref = r;
            b.append(el("b", whole ? r : r.split("/").at(-1)));
            return b;
        };
        if (def_flat) { $("prof-tree").replaceChildren(...items.slice(0, 600).map(r => leaf(r, true)),
                                                       ...(items.length > 600 ? [el("p", `${items.length - 600} more: narrow the list`, "muted")] : [])); return; }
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
                if (!narrowed) opened[d.open ? "add" : "delete"](id);
            });
            if ((narrowed && items.length < 300) || opened.has(id)) { d.open = true; fill(); }
            return d;
        }), ...node.leaves.map(r => leaf(r, false))];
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
            ran = other = sources = sourcing = picked_node = null;
            source_file = 0;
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
    const brief = t => t.length > 60 ? `${t.slice(0, 57)}…` : t;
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

    // which of the coded bits are kept: a column for each step, a row for each output
    function puncture(rows) {
        const t = table(["output", ...rows[0].map((_, i) => String(i + 1))], rows.map((r, i) => [`${i + 1}`, ...r.map(v => v ? "sent" : "—")]));
        t.className = "puncture";
        return t;
    }
    const PREVIEWS = {
        points: p => [section(`${p.points.length} points`, points(p))],
        word: p => [section(`${p.bits.length} bits`, el("code", p.bits, "prof-word")), ...p.values ? [section("Autocorrelation (against the word shifted by a number of bits; the middle is no shift)", curve(p.values, "shift (bits)", "correlation", 700, (p.values.length - 1) / 2))] : []],
        curve: p => [section(p.label ?? `${p.values.length} taps`, curve(p.values, "sample", "amplitude", p.paired ? 460 : 700))],
        parts: p => { // (an impulse response and its frequency response go side by side)
            const at = p.parts.findIndex((part, i) => part.show === "curve" && p.parts[i + 1]?.show === "response");
            if (at >= 0) p.parts[at].paired = p.parts[at + 1].paired = true;
            const out = [];
            p.parts.forEach((part, i) => {
                const got = PREVIEWS[part.show](part);
                if (part.paired && part.show === "curve") {
                    const row = el("div", undefined, "pair");
                    row.append(...got, ...PREVIEWS[p.parts[i + 1].show](p.parts[i + 1]));
                    out.push(row);
                } else if (!(part.paired && part.show === "response")) out.push(...got);
            });
            return out;
        },
        facts: p => [section("At a glance", table(["", ""], p.facts))],
        eye: p => [section(p.label, eye(p))],
        response: p => [section(p.label, response(p.db, p.paired ? 460 : 700))],
        map: p => [section("Bits to point", table(["bits", "re", "im"], p.rows))],
        table: p => [section("Table", table(p.columns, p.rows), ...p.more ? [el("p", `… and ${p.more} more rows`, "muted")] : [])],
        register: p => [section(p.label, register(p))],
        scatter: p => [section(`Where each of ${p.n} bits goes`, scatter(p),
            el("p", "Pick a bit's place along the bottom (going in) and read up to its dot to see where it comes out. The dashed line is no change. Color is the place going in: bits of one color that land far apart are spread out, so a burst of errors on the air reaches the decoder as scattered single errors.", "muted"))],
        delays: p => [section(`Delay of each of ${p.delays.length} branches`, bars(p.delays))],
        cells: p => [section(p.title ?? (p.xname ? `${p.last - p.first + 1} cells along: ${p.xname} (${(p.legend ?? []).join(", ")})` : `Cells: the first ${p.symbols} symbols over carriers ${p.first} to ${p.last} (the pilots move from one symbol to the next)`), cells(p))],
        carriers: p => [section(`Carriers across ${p.n_fft} bins (active in blue, pilots marked)`, carriers(p))],
        trellis: p => [section(`Trellis: ${p.states} states, every state going ${p.inputs ?? 2} ways on the next input${p.states > 8 ? ` (the first 4 of ${p.states / 2} butterflies like it, side by side)` : ""}`, trellis(p))],
        puncture: p => [section("Puncturing: which coded bits are sent, repeating", puncture(p.rows))],
        matrix: p => [section(`Generator matrix G: ${p.rows} message bits × ${p.cols} codeword bits (a row is the codeword of a message of a single one)`, ldpc({...p, row_name: "message bit (row of G)", col_name: "codeword bit (column of G)"}))],
        weights: p => [section(`How many ones the codewords have (${p.exact ? "all " : "a sample of "}${p.words} of them${p.smallest ? `; the fewest seen is ${p.smallest}, the code's distance at most` : ""})`, histogram(p.pairs, "ones in a codeword"))],
        lines: p => [section(p.label, lines(p))],
        bars: p => [section(p.label, bars(p.values, p))],
        bands: p => [section(p.label, frequency_bands(p.bands, p.xname, p.labels))],
        blocks: p => [section("What it is made of, in order", blocks(p.items))],
        ldpc: p => [section(`Parity-check matrix H: ${p.rows} checks × ${p.cols} bits (each row is one check, adding up the bits it has a one under)`, ldpc(p)),
            section(`The first ${p.first.length} checks, bit by bit (each dot is a bit that check adds up)`, ldpc_checks(p)),
            section("Ones in each bit's column (the bits' degree)", histogram(p.bit_degrees, "ones in a bit's column")),
            section("Ones in each check's row (the checks' degree)", histogram(p.check_degrees, "ones in a check's row"))],
        fields: p => [...p.fields.some(f => /^\d+$/.test(f.bits ?? "")) ? [section("Fields, to scale", ...field_strips(p.fields))] : [],
            section("Fields, in the order read", table(["", "field", "bits", "present when", "values"],
                p.fields.map(f => [f.part, f.name, f.bits ?? "", f.if, Object.entries(f.values).slice(0, 12).map(([k, v]) => `${k} ${v}`).join(", ")])))],
    };

    // the charts of what a definition does run it, so they are made when asked for: a button, then how far it is (with a way to give up),
    // then the charts, kept in this browser to be shown again without running it
    const behaving = new Map(); // ref -> {fraction, text} while it runs, {error} where it failed, {preview, when} once made
    const KEPT = "rpps.behavior.";
    const kept = r => {
        if (behaving.has(r)) return behaving.get(r);
        try {
            const got = JSON.parse(localStorage.getItem(KEPT + r));
            if (got?.preview) { behaving.set(r, got); return got; }
        } catch { /* (nothing kept, or what is no longer readable) */ }
        return undefined;
    };
    const keep = (r, got) => {
        behaving.set(r, got);
        try { localStorage.setItem(KEPT + r, JSON.stringify(got)); } catch { /* (the browser's store is full: it stays here for this visit) */ }
    };
    const run_behavior = r => {
        behaving.set(r, {fraction: 0, text: "starting"});
        shell.send({type: "behavior", ref: r});
        paint();
    };
    function behavior_of(r) {
        const now = kept(r), box = section("What it does");
        if (now?.preview) {
            const again = button("Run again", () => { try { localStorage.removeItem(KEPT + r); } catch { /* (as above) */ } run_behavior(r); });
            again.title = `made ${new Date(now.when).toLocaleString()}`;
            const made = el("p", `Made ${new Date(now.when).toLocaleString()}. `, "muted");
            made.append(again);
            return [section("What it does", ...PREVIEWS[now.preview.show](now.preview)), made];
        }
        if (now?.error) box.append(el("p", now.error, "warning"));
        if (now && !now.error) {
            const bar = el("progress");
            bar.max = 1;
            bar.value = now.fraction;
            bar.className = "behaving";
            box.append(bar, button("Cancel", () => { shell.send({type: "behavior_stop", ref: r}); behaving.delete(r); paint(); }), el("p", `${Math.round(now.fraction * 100)}% — ${now.text}`, "muted"));
        } else {
            box.append(el("p", ref_is_profile(r) ? "Sends the profile's own transmission through falling noise and counts how often its receiver gets it back, so that it can be compared with others: it takes up to ten seconds or so."
                : "Runs the definition on test data over a range of conditions (noise, sizes, timing), so that it can be compared with others: it takes up to ten seconds or so; a beacon's makes a whole frame first and takes up to a minute.", "muted"),
                button(now?.error ? "Try again" : "Generate behavior charts", () => run_behavior(r)));
        }
        return [box];
    }
    const ref_is_profile = r => r.startsWith(PROFILE);

    function overview(d) {
        const out = [...glance(d)];
        if (found.preview) out.push(...PREVIEWS[found.preview.show](found.preview));
        if (found.preview?.behavior) out.push(...behavior_of(ref));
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
        if (d.params.length) { // (a column no parameter fills is left out; the last, the comment, has no heading)
            const may = p => p.choices ? p.choices.map(said).join(", ") : p.type ?? "", some = d.params.some(p => may(p));
            out.push(section("Parameters", table(["name", "default", ...some ? ["may be"] : [], ""],
                d.params.map(p => [p.name, brief(said(p.default)), ...some ? [may(p)] : [], text(p.comment)]))));
        }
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

    // the step (or the branching) a node of the graph is, by its id
    function step_of(steps, id) {
        for (const s of steps) {
            if (s.id === id) return s;
            for (const b of s.branches ?? []) { const hit = step_of(b.steps, id); if (hit) return hit; }
        }
        return null;
    }

    // a definition a step uses, read in place: what it is, and what it looks like where that is easier seen than read
    const peeked = new Map(), peeking = new Set(), peek_open = new Set();
    let picked_node = null; // the step chosen in the graph of the definition shown
    let redraw = null; // paints the detail of the node chosen in the graph again (a definition has come)

    function peek(to) {
        const box = el("details", undefined, "prof-def"), sum = el("summary"), def = found.chart.definitions[to] ?? {};
        sum.append(el("b", to), el("span", text(def.about), "does"));
        box.open = peek_open.has(to);
        box.append(sum);
        const fill = () => {
            box.querySelectorAll(":scope > :not(summary)").forEach(x => x.remove());
            if (!box.open) return;
            const got = peeked.get(to);
            if (!got) { box.append(el("p", "Reading…", "muted")); return; }
            if (got.chart.comment) box.append(el("p", text(got.chart.comment)));
            if (got.chart.standard) box.append(el("p", got.chart.standard, "muted"));
            if (got.preview) box.append(...PREVIEWS[got.preview.show](got.preview));
            if (got.chart.uses.length) box.append(section("Uses", refs(got.chart.uses)));
            box.append(el("p", got.chart.file, "muted"), button("Open", () => open(to)));
        };
        box.addEventListener("toggle", () => {
            if (box.open) {
                peek_open.add(to);
                if (!peeked.has(to) && !peeking.has(to)) { peeking.add(to); shell.send({type: "definition", ref: to}); }
            } else peek_open.delete(to);
            fill();
        });
        fill();
        return box;
    }

    // what is said of the node chosen in the graph: the step as in the list, and what sets it or is set by it
    function node_detail(d, n) {
        const s = step_of(d.steps, n.id), out = [];
        if (!s) return [el("h5", n.id), el("p", n.about)];
        if (s.category === "branch") {
            out.push(el("h5", n.id));
            out.push(el("p", `${s.branches.length} branches, by what each reads`));
            out.push(table(["branch", "when", "gets"], s.branches.map(b => [b.name, b.if || "always", items(b.items, "") || b.take || ""])));
            return out;
        }
        const card = step(s);
        card.open = true;
        out.push(card);
        const sets = d.controls.filter(c => c.to === s.id), set_by = d.controls.filter(c => c.from === s.id);
        const kind = s.message || (Array.isArray(d.kinds) ? "" : Object.entries(d.kinds).find(([, id]) => id === s.id)?.[0]);
        if (kind) {
            const got = ran?.said?.shown?.[kind] ?? [];
            const box = el("div");
            if (got.length) {
                box.append(el("p", `${kind}: ${ran.said.messages[kind]?.[0] ?? got.length} received in the last Try it. The first, with where its fields are among its bits:`));
                if (frames.has(got[0])) box.append(frames.opener(got[0], ref.slice(PROFILE.length)));
                const raw = el("details");
                raw.append(el("summary", "The message"), el("pre", JSON.stringify(got[0], null, 2)));
                box.append(raw);
            } else {
                box.append(el("p", `This step gives ${kind} messages.`), button("Try it on its test data", () => { tab = "try"; paint(); run(); }));
            }
            out.push(section("Gives", box));
        }
        if (s.uses.length) out.push(section("Uses", ...s.uses.map(peek)));
        if (sets.length) out.push(section("Set by", table(["from", "sets", "to"], sets.map(c => [c.from, c.param, c.value]))));
        if (set_by.length) out.push(section("Sets", table(["step", "parameter", "to"], set_by.map(c => [c.to, c.param, c.value]))));
        return out;
    }

    const chain_view = () => localStorage.getItem("profile-chain") === "list" ? "list" : "graph";

    function graph_of(d) {
        const box = el("div", undefined, "flow-split"), detail = el("div", undefined, "flow-detail");
        const idle = () => detail.replaceChildren(el("p", "Choose a step for what it does, what sets it and what it reads. The arrow keys move between steps.", "muted"));
        idle();
        let at = null;
        const show = n => {
            const same = at?.i === n.i, top = detail.scrollTop;
            at = n;
            picked_node = n.i;
            detail.replaceChildren(...node_detail(d, n));
            if (same) detail.scrollTop = top; // (a definition has come: where it is read stays)
        };
        redraw = () => { if (at && detail.isConnected) show(at); };
        const run = ran?.said && ran.said.rows ? ran.said : null;
        const drawn = flowgraph.draw(found.graph, {pick: show, run});
        const back = drawn.nodes().find(n => n.i === picked_node); // (the step chosen stays chosen over Graph and List, and the tabs)
        if (back) { drawn.select(back.i); show(back); }
        if (run) drawn.box.prepend(el("p", run.first_empty ? `The last Try it: nothing came out of “${run.first_empty}”.` : "The last Try it: what each step gave is on its box.", "muted"));
        box.append(drawn.box, detail);
        return box;
    }

    function chain(d) {
        const out = [], box = el("div", undefined, "chain");
        const as = found.graph ? chain_view() : "list";
        if (found.graph) {
            const toggle = el("div", undefined, "segments chain-view");
            for (const [key, label] of [["graph", "Graph"], ["list", "List"]]) {
                const b = button(label, () => { localStorage.setItem("profile-chain", key); paint(); });
                b.classList.toggle("chosen", key === as);
                toggle.append(b);
            }
            box.append(toggle);
        }
        box.classList.toggle("graph", as === "graph");
        box.append(...(as === "graph" ? [graph_of(d)] : bands(d.steps)));
        out.push(section("Steps, in receive order", box));
        if (d.left_out.length) out.push(section("Left out with the default parameters",
            table(["step", "it is in when"], d.left_out.map(s => [s.id || s.step, said(s.when)]))));
        if (d.controls.length) out.push(section("What a frame sets as it is read",
            table(["from", "sets", "to"], d.controls.map(c => [c.from, `${c.to}.${c.param}`, c.value]))));
        return out;
    }

    // ---- the files a definition is made of, to read together: it, what it extends, and the definitions it uses

    const FROM = {this: "this", extends: "extends", uses: "uses"};
    const hits = (text, find) => find ? text.toLowerCase().split(find).length - 1 : 0;

    function source() {
        const d = found.chart;
        if (!d.uses.length && !d.parents.length) return [section("As written", code.view(found.source))];
        if (!sources || sources.ref !== ref) {
            if (sourcing !== ref) { sourcing = ref; shell.send({type: "sources", ref, uses: d.uses.concat(Object.keys(d.definitions).filter(r => !d.uses.includes(r)))}); }
            return [section("As written", code.view(found.source)), el("p", "Reading the files it extends and uses…", "muted")];
        }
        const files = sources.files, find = source_find.toLowerCase();
        const side = el("div", undefined, "src-list"), view = el("div", undefined, "src-view");
        function refresh() {
            const list = [];
            files.forEach((f, i) => {
                const n = hits(f.text, find) + hits(f.resolved, find);
                if (find && !n) return;
                const b = button("", () => { source_file = i; refresh(); });
                b.append(el("b", f.ref), el("span", FROM[f.role], `badge${f.role === "this" ? " picked" : ""}`), ...(find ? [el("small", `${n}`, "muted")] : []));
                b.classList.toggle("chosen", i === source_file);
                list.push(b);
            });
            side.replaceChildren(...(list.length ? list : [el("p", "No file has that.", "muted")]));
            const f = files[source_file] ?? files[0], resolved = source_how === "resolved";
            const head = el("div", undefined, "src-head");
            head.append(el("b", f.ref), el("span", f.file, "muted"));
            const toggle = el("div", undefined, "segments chain-view");
            for (const [key, label] of [["written", "As written"], ["resolved", "With what it extends"]]) {
                const b = button(label, () => { source_how = key; refresh(); });
                b.classList.toggle("chosen", key === source_how);
                toggle.append(b);
            }
            head.append(toggle, button("Open", () => open(f.ref)));
            const parts = [head];
            if (resolved && f.origin) {
                const rows = Object.entries(f.origin).map(([k, from]) => [k, from === f.ref ? "its own" : from]);
                const fold = el("details", undefined, "origin");
                fold.append(el("summary", `Where each of its ${rows.length} keys is from`), table(["key", "from"], rows));
                parts.push(fold);
            }
            parts.push(code.view(resolved ? f.resolved : f.text));
            if (f.cut) parts.push(el("p", "Cut here: the page keeps only so much text.", "muted"));
            view.replaceChildren(...parts);
        }
        const finder = el("input");
        finder.type = "search";
        finder.placeholder = "find in the files";
        finder.value = source_find;
        finder.setAttribute("aria-label", "find in the files");
        finder.addEventListener("input", () => { source_find = finder.value; refresh(); });
        refresh();
        const box = el("div", undefined, "sources"), left = el("div", undefined, "src-side");
        left.append(finder, side);
        box.append(left, view);
        return [section(`${files.length} files`, box), ...(sources.left_out ? [el("p", `${sources.left_out} more definitions are not listed.`, "muted")] : [])];
    }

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
        frames.style.minWidth = "11em";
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
    function timeline(t) {
        const out = [], when_ = when(t, found?.chart?.requires?.baud);
        if (when_) out.push(section("When the messages came", when_));
        for (const [kind, shown] of Object.entries(t.shown)) {
            const strip = shown.length ? frame_strip(shown[0]) : null;
            if (strip) out.push(section(`What a ${kind} is made of`, strip));
        }
        return out;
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
        if (t.spectrum) {
            const baud = found?.chart?.requires?.baud;
            out.push(section(`Transmit spectrum: 99% of the power in ${freq(t.spectrum.obw)}${baud ? "; the dashed lines are half the symbol rate on each side" : ""}`, spectrum(t.spectrum, baud)));
        }
        out.push(...timeline(t));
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

    // ---- two definitions of a kind side by side: their pictures, on the same axes

    function choose_definition() {
        const box = el("form", undefined, "ask"), name = el("input"), names = el("datalist"), go = el("button", "Compare"), kind = ref.split("/")[0];
        names.id = "prof-others";
        names.append(...(refs_ ?? []).filter(r => r.startsWith(kind + "/") && r !== ref).map(r => Object.assign(el("option"), {value: r})));
        name.setAttribute("list", names.id);
        name.placeholder = `another ${kind}, as ${(refs_ ?? []).find(r => r.startsWith(kind + "/") && r !== ref) ?? kind + "/..."}`;
        name.required = true;
        go.className = "primary";
        box.append(el("label", `Compare ${ref} with`), name, names, go);
        box.addEventListener("submit", e => {
            e.preventDefault();
            other = {ref: name.value.trim(), found: null, swapped: false};
            shell.send({type: "definition", ref: other.ref});
            tab = "compare";
            sheet.close();
            paint();
        });
        sheet.show("Compare definitions", box);
        name.focus();
    }
    // what a definition shows, as [{key, nodes}]: the pictures one after the other, each under a key that says what kind it is, so that
    // the same kind of picture of two definitions can be set across from each other
    function shown_parts(x) {
        const out = [{key: "glance", nodes: glance(x.found.chart)}], seen = new Map();
        const add = part => {
            const n = seen.get(part.show) ?? 0;
            seen.set(part.show, n + 1);
            out.push({key: `${part.show}#${n}`, nodes: PREVIEWS[part.show](part), part});
        };
        const preview = x.found.preview;
        if (preview?.show === "parts") preview.parts.forEach(add);
        else if (preview) add(preview);
        else out.push({key: "none", nodes: [el("p", "No picture.", "muted")]});
        if (preview?.behavior) {
            const made = kept(x.ref)?.preview;
            if (made?.show === "parts") { out.push({key: "behavior-note", nodes: behavior_of(x.ref).slice(1)}); made.parts.forEach(add); }
            else out.push({key: "behavior", nodes: behavior_of(x.ref)});
        }
        return out;
    }
    // the lines of two definitions on one chart, where they are of the same thing (the same axes' names): [[left, right]]
    function overlays(left, right) {
        const lines_of_ = list => list.filter(p => p.part?.show === "lines").map(p => p.part);
        const out = [];
        const R = lines_of_(right);
        for (const a of lines_of_(left)) {
            const plain = n => n.replace(/ of \d+$/, ""), b = R.find(c => c.yname === a.yname && plain(c.xname) === plain(a.xname)); // ("wrong bits in a block of 64": whatever the block's size)
            if (!b) continue;
            const named = (part, name) => part.series.map(s => ({...s, x: s.x ?? part.x, name: `${name}: ${s.name}`}));
            out.push({show: "lines", xname: plain(a.xname), yname: a.yname, x: a.x, log: a.log && b.log, ylim: [Math.min(a.ylim[0], b.ylim[0]), Math.max(a.ylim[1], b.ylim[1])],
                      label: `Both on one chart: ${a.yname}`, series: [...named(a, pair_names[0]), ...named(b, pair_names[1])]});
        }
        return out;
    }
    let pair_names = ["", ""];
    function compared_definitions() {
        if (!other.found) return [el("p", other.error ?? "reading…", other.error ? "warning" : "muted")];
        const pair = other.swapped ? [other, {ref, found}] : [{ref, found}, other], bar = el("div", undefined, "diff-bar");
        const swap = button("⇄ Swap", () => { other.swapped = !other.swapped; paint(); });
        const both = button("Generate behavior charts for both", () => {
            for (const x of pair) if (!kept(x.ref) && x.found.preview?.behavior) run_behavior(x.ref);
        });
        both.hidden = !pair.some(x => x.found.preview?.behavior && !kept(x.ref));
        bar.append(swap, both);
        const names = el("div", undefined, "compare-row");
        for (const x of pair) { const head = el("h3"); head.append(link_to(x.ref, x.ref)); names.append(head); }
        const [left, right] = pair.map(x => x.found.chart.error ? [{key: "error", nodes: [el("p", x.found.chart.error, "warning")]}] : shown_parts(x));
        const rows = [], taken = new Set();
        for (const l of left) {
            const j = right.findIndex((r, i) => !taken.has(i) && r.key === l.key);
            if (j >= 0) taken.add(j);
            rows.push([l.nodes, j >= 0 ? right[j].nodes : []]);
        }
        right.forEach((r, i) => { if (!taken.has(i)) rows.push([[], r.nodes]); });
        const grid = el("div", undefined, "compare-grid");
        for (const [l, r] of rows) {
            const row = el("div", undefined, "compare-row"), a = el("div", undefined, "compare-col"), b = el("div", undefined, "compare-col");
            a.append(...l);
            b.append(...r);
            row.append(a, b);
            grid.append(row);
        }
        pair_names = pair.map(x => x.ref.replace(/^[a-z]+\//, ""));
        const together = overlays(left, right).map(part => section(part.label, lines(part)));
        return [bar, names, grid, ...together];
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
        compare: {label: "Compare", has: () => !!other, show: d => ref.startsWith(PROFILE) ? compared() : compared_definitions()},
        source: {label: d => d.uses.length || d.parents.length ? "Sources" : "Source", has: () => true, show: source},
    };

    function paint() {
        const profile = !!ref?.startsWith(PROFILE), d = found?.chart;
        $("prof-empty").hidden = !!ref;
        $("prof-head").hidden = !ref;
        $("prof-actions").hidden = !profile || !d || d.abstract;
        $("prof-def-actions").hidden = profile || !d || d.abstract || !!d.error;
        $("prof-name").textContent = profile ? ref.slice(PROFILE.length) : ref ?? "";
        $("prof-standard").textContent = d?.standard ?? "";
        const bench = shell.part("workbench").opened();
        $("prof-workbench").disabled = !bench;
        $("prof-workbench").title = bench ? "this profile's chain, on the file open in the Workbench" : "open a file in the Workbench first";
        $("prof-generator").title = "make a signal with this profile";
        if (!d) { $("prof-tabs").replaceChildren(); $("prof-body").replaceChildren(); return; }
        if (!TABS[tab].has(d)) tab = "overview";
        $("prof-tabs").replaceChildren(...Object.entries(TABS).filter(([, t]) => t.has(d)).map(([key, t]) => {
            const b = button(typeof t.label === "function" ? t.label(d) : t.label, () => { tab = key; paint(); });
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
    $("prof-compare-def").addEventListener("click", choose_definition);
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
        sources(msg) {
            if (msg.ref !== ref) return;
            sources = msg;
            if (tab === "source") paint();
        },
        definitions(msg) {
            refs_ = msg.refs;
            definition_levels();
            tree();
            palette.refresh();
        },
        tried(msg) {
            if (msg.ref !== ref) return;
            ran = {said: msg};
            paint();
        },
        behaving(msg) {
            if (!behaving.has(msg.ref) || behaving.get(msg.ref).preview) return; // (one given up on, or made)
            behaving.set(msg.ref, {fraction: msg.fraction, text: msg.text});
            if (msg.ref === ref || msg.ref === other?.ref) paint();
        },
        behaved(msg) {
            if (msg.stopped) return;
            keep(msg.ref, {preview: msg.preview, when: Date.now()});
            if (msg.ref === ref || other?.ref === msg.ref) paint();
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
            if (msg.ref !== ref && peeking.has(msg.ref)) { peeked.set(msg.ref, msg); redraw?.(); return; }
            if (msg.ref !== ref) return; // (another was chosen since)
            found = msg;
            $("prof-said").textContent = "";
            paint();
        },
        error(msg) {
            const WHERE = {
                frame: () => frames.heard(msg),
                near: () => shell.part("monitor").near(msg),
                definition: () => {
                    if (!peeking.has(msg.ref)) return false;
                    peeked.set(msg.ref, {chart: {comment: msg.text, standard: "", uses: [], file: ""}, preview: null});
                    redraw?.();
                },
                behavior: () => { behaving.set(msg.ref, {error: msg.text}); if (msg.ref === ref) paint(); },
                try: () => { if (msg.ref === ref) { ran = {error: msg.text}; paint(); } },
                new_profile: () => sheet.show("New profile from this", el("p", msg.text, "warning"), button("Try another name", new_from)),
            };
            if (WHERE[msg.asked] && WHERE[msg.asked]() !== false) return;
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
    bar.append(full, closer(() => drawer.close(), "close (Esc)"));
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
