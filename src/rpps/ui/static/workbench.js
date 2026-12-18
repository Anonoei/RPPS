"use strict";
// The workbench view: a file's samples, symbols or bits, the steps applied to them, and each layer they give. What is
// shown came out of the file: it goes in as text, never as HTML
{

const CATEGORIES = ["signal", "sync", "wave", "symbol", "code", "link"];
// the views each kind of layer can be seen in: a view with no plot chosen yet opens on the one at its place
const VIEWS = {samples: ["spectrum", "waterfall", "iq", "slicer", "constellation", "file", "amplitude", "phase", "frequency", "eye", "analog",
                         "persistence", "lines", "cyclic", "autocorrelation", "ofdm", "bursts", "hops", "time_plan", "burst_stats"],
               symbols: ["constellation", "iq", "spectrum", "evm", "soft", "symbol_raster", "impulse", "sync", "autocorrelation"],
               bits: ["raster", "hex", "messages", "table", "columns", "autocorrelation", "sync"], messages: ["messages", "table", "timeline"],
               read: ["messages", "raster", "hex", "table", "timeline", "columns", "autocorrelation", "sync"]}; // (bits a step has read messages from)
// what a chain with no layer for a plot needs, by the first kind of layer that shows it
const NEEDS = [["samples", "needs samples"], ["symbols", "needs symbols: add Recover timing"], ["bits", "needs bits: add Demap"],
               ["read", "needs messages: add Deframe"], ["messages", "needs messages: add Deframe"]];
// the plots read best off the recording as it came; the rest off the last layer that shows them
const EARLIEST = new Set(["file", "spectrum", "waterfall", "persistence", "bursts", "hops", "time_plan", "burst_stats"]);
// and those that belong on one layer: choosing one puts the view there, wherever the chain is being looked at
const PLACED = new Set(["eye", "evm", "soft", "symbol_raster", "impulse", "file", "bursts", "hops", "time_plan", "burst_stats"]);
// sets of views for a job
const LAYOUTS = {"Bursty signal": ["waterfall", "bursts", "time_plan", "burst_stats"],
                 "Check a PSK signal": ["constellation", "eye", "evm", "spectrum"],
                 "Find the framing": ["raster", "autocorrelation", "sync", "columns"],
                 "Look at a new recording": ["spectrum", "waterfall", "amplitude", "lines"]};
const SEARCH = {samples: ["Identify signals", "the signals here, and the steps that give their symbols"],
                symbols: ["Look for a code", "a code these symbols carry, or what each turn of them demaps to"],
                bits: ["Search these bits", "codes, scramblers, HDLC and frames in what the last step gave"],
                messages: ["Read the messages", "the fields these messages share, and the check they carry"]};
const TABLE_ROWS = 200; // rows of the table asked for
const FOUND = "found by search"; // what the comment of a step a search added begins with (rpps.ui.workbench.FOUND)
const USUAL = 5; // the steps said to usually come next
const SHOWN = 40; // entries of the picker drawn: more are found by typing
const opened = new Set(); // the kinds whose "more settings" are open
const FIRST = ["Shift frequency", "Resample", "Low-pass", "Matched filter", "Recover timing", "Recover carrier", "Demap",
               "Turn symbols", "Descramble", "Block decode", "Convolutional decode", "Deinterleave", "Line code", "Deframe", "Check CRC", "Read header"];
let state = null, forms = {}, usually = {}, layer = 0, next = 1, awaiting = null; // awaiting: the pane the next bytes are for
let adding = false, added = false, editing = null, searched = false, cut_search = 0; // searched: a Search and add is running (the panel closes when it has added); cut_search: a Cut out and search was asked: 1 asked, 2 cut (the search follows)
const origins = new Map(); // a step as JSON -> how it came to the chain: "picked", "profile" or "edited" (a search's say so in their comment)
let pending = null; // what the step now being made is, once it comes // the panel under the chain is open; the layer whose settings are (0: the input's)
let traced = null; // the selection: {pane, layer, message, spans: {layer: [first, stop]}}
let moved = null; // symbols just turned: where they are in the state to come
// what the server last sent of each view of each layer, to look through once it is gone: "layer plot" -> it
const seen = new Map();
const asked_of = shell.opened.query.view === "workbench" ? shell.opened : {query: {}, hash: {}};
const read = text => { try { return JSON.parse(text); } catch { return null; } };
const asked_panes = read(asked_of.hash.panes);
let panes = (Array.isArray(asked_panes) && asked_panes.length ? asked_panes.slice(0, 8) : saved("views", [{}, {}])).map(p => pane(p ?? {}));
let side_by_side = asked_of.query.side === undefined ? saved("side_by_side", false) : asked_of.query.side === "1";
// where each view is (dock.js): as the address says, else as kept, else all of them in a row or a column
const docked = dock($("panes"), {items: () => panes, changed: () => keep()});
docked.restore(asked_panes ? read(asked_of.hash.dock) : saved("dock", null), side_by_side);
// a file and the steps on it that the address (or the page, over a server begun again) had: offered, not done
let offer = null;
{
    const steps = read(asked_of.hash.steps), at = read(asked_of.hash.at);
    const {capture = "", file = capture, from = ""} = asked_of.query;
    if (file && (capture || Array.isArray(steps))) offer = {capture, file, from, source: at, steps: Array.isArray(steps) ? steps : []};
}
let queue = [], restoring = false; // what restoring still has to ask, one change at a time
const sourcebox = $("sourcebox"), rate = $("rate"); // (held: the source card is drawn again round them)
const kept = new Map(); // the samples (`samples_of`) -> {layer, items}: the boxes on them, drawn or surveyed
const asked = new Map(); // layer -> the survey asked for and not yet answered

function saved(key, otherwise) {
    try { return JSON.parse(localStorage.getItem(key)) ?? otherwise; } catch { return otherwise; }
}
// how views are laid out, as kept and as the address says it
const layout = views => JSON.stringify(views.map(({plot, pin, width, spans, bits, opts}) => ({plot, pin, width, spans, bits, opts})));
function keep() {
    localStorage.setItem("views", layout(panes));
    localStorage.setItem("side_by_side", JSON.stringify(side_by_side));
    localStorage.setItem("dock", JSON.stringify(docked.saved()));
}
// a view: a plot (null: none chosen yet) of a layer. pin null follows the layer chosen on the left, where that shows the plot
function pane({plot = null, pin = null, width = 256, spans = {}, bits = "", opts = {}} = {}) {
    if (!plotmenu.types().includes(plot)) plot = null;
    spans = {iq: 400, constellation: 4000, slicer: 2000, ...spans};
    for (const k of ["amplitude", "phase", "frequency"]) delete spans[k]; // (those are read whole, and thinned where they are drawn)
    // sel: a span dragged on a trace [first, last]; sl: the slicer's controls; ref: the table's reference row (null: none)
    // band: the share of the band zoomed to; tfrom: items past "From" this view begins at; tspan: samples a waterfall
    // shows (0: all); waiting: when the view not yet answered was asked for; dirty: to be asked again after it
    return {id: 0, plot, pin, width, spans, bits, opts, why: null, at: 0, type: null, rep: null, shown: null, box: null,
            sel: null, sl: null, ref: null, only: false, picked: null, rows: null,
            band: [0, 1], tfrom: 0, tspan: 0, waiting: 0, dirty: false, sent: 0, msgs: null};
}

// a step's category and what its form says
function kindOf(step) {
    // (a profile's branch step is shown, not edited)
    const category = "branch" in step ? "branch" : CATEGORIES.find(c => c in step);
    const kind = step[category];
    return {category, kind, form: (forms[category] || {})[kind] || {verb: kind, on: [], keys: {}, pick: null, names: []}};
}
// a step in words: what it does, then with what
function parts(step) {
    const {category, form} = kindOf(step);
    const turned = state.layers.find(l => l.step === step)?.turned;
    if (turned !== null && turned !== undefined) return ["Rotate", `${turned}°`];
    if (step.signal === "conjugate") return ["Invert spectrum", ""];
    if ("branch" in step) return ["Branches", Object.keys(step.branches || {}).join(", ")];
    const detail = Object.entries(step).filter(([k]) => ![category, "id", "message", "comment"].includes(k)).map(([k, v]) => {
        if (k === form.pick) return String(v).replace(/\/guess\/\S+/, " (guessed)");
        const key = form.keys[k], unit = stepform.unit_of(key);
        const t = key ? stepform.name_of(key) : k, title = /^[A-Z][a-z]/.test(t) ? t[0].toLowerCase() + t.slice(1) : t;
        if (typeof v === "boolean") return v ? title : `${title}: no`;
        // (a long list, a burst step's carriers: how many; ✎ shows them)
        const told = typeof v === "string" ? v : typeof v === "number" ? stepform.with_unit(v, unit) : JSON.stringify(v);
        return `${title} ${Array.isArray(v) && told.length > 40 ? `(${v.length})` : told}`;
    });
    return [form.verb, detail.join(", ")];
}
const named = step => parts(step).join(" ").trim();
const chained = layers => layers.filter(l => !l.preview); // (without the one being tried, which comes after them)
const last = () => chained(state.layers).at(-1);
const hz = freq;
// "2.4M", "48k", "4e6" -> a number, NaN otherwise
const number = text => {
    const m = /^\s*([-+0-9.eE]+)\s*([kMG]?)\s*$/.exec(text);
    return m ? Number(m[1]) * ({"": 1, k: 1e3, M: 1e6, G: 1e9})[m[2]] : NaN;
};

// the change the server is making: said with the time it has taken, and a button to stop it
let working = null, ticking = null;
function busy(now) {
    if (!!now === !!working) { if (now) working = now; return; }
    working = now;
    clearInterval(ticking);
    $("busy").hidden = true;
    if (now) {
        $("busy-text").textContent = "";
        $("busy-bar").removeAttribute("value");
        $("stop").disabled = false;
        $("stop").textContent = "Cancel";
        $("built").textContent = "";
        ticking = setInterval(() => {
            const seconds = (performance.now() - working.since) / 1000;
            $("busy").hidden = seconds < 0.4; // (what is quick does not flash)
            $("busy-what").textContent = `${working.what}… ${seconds.toFixed(0)} s`;
        }, 200);
    }
    if (state) { adder(); undoable(); }
}

const undoable = () => {
    $("undo").disabled = !state.undo || state.searching || !!working;
    $("redo").disabled = !state.redo || state.searching || !!working;
};

function stated(msg) {
    if (msg.upload) shell.limit(msg.upload);
    if (msg.usually) usually = msg.usually;
    if (msg.forms) { forms = msg.forms; constellations(); busy(null); } // (joined: "busy" follows if it is)
    if (msg.profiles) $("profiles").replaceChildren(...msg.profiles.map(p => el("option", p)));
    document.body.classList.toggle("has-file", !!msg.layers?.length);
    const another = !state || msg.file !== state.file;
    const changed = another || msg.tab !== state.tab || JSON.stringify(msg.layers) !== JSON.stringify(state.layers); // (another chain of the file: another set of layers)
    const carded = changed || msg.cf !== state.cf;
    const grew = another || msg.layers.length > state.layers.length;
    const steps = state && !another ? state.layers.length : 0;
    const before = state && !another ? chained(state.layers).length : 0;
    const mod = state?.mod;
    const edited = !another && editing !== null ? state.layers[editing]?.step : null;
    state = msg;
    if (another) { origins.clear(); cut_search = 0; searched = false; }
    for (const step of steps_of(state.layers)) { // (a step new to the chain is marked by what asked for it)
        const key = JSON.stringify(step);
        if (pending && !origins.has(key)) origins.set(key, pending);
    }
    if (changed) pending = null;
    if (another) { // (opened from a signal of the Monitor: what it made of it, and the way back)
        const from = shell.handoff && Date.now() - shell.handoff.at < 20000 ? shell.handoff.text : "";
        shell.handoff = null;
        $("origin").firstElementChild.textContent = from;
        $("origin").hidden = !from;
    }
    if (another) { adding = state.layers.length === 1; editing = null; $("saved").replaceChildren(); $("filter").value = ""; }
    else if (chained(state.layers).length > before) { editing = null; $("filter").value = ""; added = true; if (searched) adding = false; }
    if (another) kept.clear();
    if (changed) {
        asked.clear();
        seen.clear();
        traced = null;
        $("surveyed").textContent = "";
        for (const p of panes) { p.sel = p.picked = p.msgs = null; p.waiting = 0; p.dirty = false; }
    }
    if (another) for (const p of panes) { p.band = [0, 1]; p.tfrom = p.tspan = 0; }
    if (changed && editing !== 0) {
        // (the settings stay open while the step they are of stays where it is)
        const now = edited && state.layers.length === steps ? state.layers[editing].step : null;
        if (!now || kindOf(now).category !== kindOf(edited).category || kindOf(now).kind !== kindOf(edited).kind) editing = null;
    }
    if (changed) {
        $("saved").replaceChildren();
        $("built").textContent = "";
    }
    if (another || state.mod !== mod) $("mod").value = state.mod;
    if (moved && !another) {
        // the views stay on the symbols they were on, and those after them
        const to = i => i === moved.at ? moved.to : i > moved.at ? i + moved.delta : i;
        layer = to(layer < 0 ? 0 : Math.min(layer, steps - 1));
        for (const p of panes) if (p.pin !== null) p.pin = to(p.pin);
        keep();
    } else {
        layer = grew ? state.layers.length - 1 : layer;
    }
    moved = null;
    layer = Math.max(0, Math.min(layer, state.layers.length - 1));
    if (another) $("built").textContent = "";
    if (another) $("start").value = 0;
    header();
    selection_said();
    if (carded || msg.forms) { chain(); picker(); }
    adder();
    if (changed) {
        if (another) build(); else look();
        if ($("surveying").checked) survey();
    }
    list_boxes();
    offered();
}

// ---- what the address keeps of the chain, and putting it back

const steps_of = layers => chained(layers).slice(1).map(l => l.step);

// the file and steps there are now, in the words of `offer`
function held() {
    const first = state?.layers[0];
    if (!first) return null;
    const source = state.kind === "bits" ? null : {
        fs: first.Fs, sps: state.kind === "samples" ? first.sps : null, start: state.start ? state.start / first.Fs : null,
        seconds: first.count < state.total ? first.count / first.Fs : null};
    const captures = [...$("captures").options].map(o => o.value);
    return {capture: captures.includes(state.file) ? state.file : "", file: state.file, from: Number($("start").value) || "",
            source, steps: steps_of(state.layers)};
}

function offered() {
    if (offer && state && state.file === offer.file && JSON.stringify(steps_of(state.layers)) === JSON.stringify(offer.steps)) {
        if (offer.from) { $("start").value = offer.from; look(); }
        offer = null;
        restoring = false;
    }
    $("restore").hidden = !offer || !state;
    if ($("restore").hidden) return;
    const open = state.file === offer.file;
    const can = open || [...$("captures").options].some(o => o.value === offer.capture);
    const steps = offer.steps.length ? `${offer.steps.length} step${offer.steps.length > 1 ? "s" : ""} on ` : "";
    $("restore-what").textContent = `This page had ${steps}${offer.file}.` +
        (can ? "" : " Open that file, then restore.");
    $("restore-go").disabled = !can || restoring;
}

function restore() {
    const open = state.file === offer.file;
    queue = open ? steps_of(state.layers).map((_, i) => ({type: "remove", step: i})).reverse()
                 : [{type: "open", name: offer.capture}];
    if (offer.source) queue.push({type: "source", ...offer.source});
    if (offer.steps.length) queue.push({type: "add", steps: offer.steps});
    restoring = true;
    $("note").textContent = "";
    shell.send(queue.shift());
    offered();
}

// the change before is done: the next, and after the last the offer is over
function restored() {
    if (!restoring) return;
    if (queue.length) { shell.send(queue.shift()); return; }
    restoring = false;
    if (offer?.from) { $("start").value = offer.from; look(); }
    offer = null;
    offered();
}

function link() {
    const at = offer ?? held();
    const query = {source: shell.kind() === "file" ? "" : shell.kind(), side: side_by_side ? 1 : "",
                   survey: $("surveying").checked ? 1 : ""};
    const hash = {};
    const place = JSON.stringify(docked.saved()), usual = JSON.stringify({split: "column", sizes: [1, 1], kids: [0, 1]});
    if (layout(panes) !== layout([pane(), pane()]) || (place !== usual && !side_by_side)) { // (an address says only what was changed)
        hash.panes = layout(panes);
        hash.dock = place;
    }
    if (at) {
        Object.assign(query, {capture: at.capture, file: at.file === at.capture ? "" : at.file, from: at.from});
        if (at.steps.length) hash.steps = JSON.stringify(at.steps);
        if (at.source) hash.at = JSON.stringify(at.source);
    }
    return {query, hash};
}

// what the server says, by its type
const HEARD = {
    state: stated,
    moved: msg => { moved = msg; },
    boxes: msg => {
        if (!asked.has(msg.layer)) return; // (of what was shown before)
        surveyed(msg.layer, asked.get(msg.layer), msg.items);
        asked.delete(msg.layer);
    },
    busy: msg => busy({what: msg.what, since: performance.now() - msg.seconds * 1000}),
    progress: msg => {
        const seconds = working ? (performance.now() - working.since) / 1000 : 0;
        const left = msg.total && msg.done > 0 && seconds > 3 ? Math.max(0, Math.round(seconds * (msg.total - msg.done) / msg.done)) : null; // (a guess, from the pace so far)
        $("busy-text").textContent = msg.total ? `${msg.text} (${msg.done} of ${msg.total}${left === null ? "" : `, about ${left} s left`})` : msg.text;
        if (msg.total) $("busy-bar").value = msg.done / msg.total;
        else $("busy-bar").removeAttribute("value"); // (how much is left is not known)
    },
    idle: () => {
        busy(null);
        restored();
        searched = false; // (however the search ended)
        if (cut_search === 2) { // (the cut is done: now the search)
            cut_search = 0;
            searched = true;
            $("note").textContent = "";
            shell.send({type: "build", mod: null});
        } else cut_search = 0;
    },
    said: msg => { $("built").textContent = msg.text; if (cut_search === 1) cut_search = 2; },
    files: msg => shell.listed(msg),
    checked: msg => {
        if (!checking) return;
        const {key, pane, a, b} = checking;
        checking = null;
        $("built").textContent = msg.text;
        if (!msg.found) return;
        const mine = {name: `checksum_${a}`, start: a, bits: b - a + 1, type: "checksum"};
        labelled.set(key, [...(labelled.get(key) ?? []).filter(f => f.start + f.bits <= a || f.start > b), mine].sort((x, y) => x.start - y.start));
        if (panes.includes(pane)) again(pane);
    },
    fields: msg => {
        if (!suggesting) return;
        labelled.set(suggesting.key, msg.fields);
        $("built").textContent = `${msg.fields.length} fields suggested` + (msg.check ? `; ${msg.check}` : "; no checksum found") + ": rename or clear them, then Read by names";
        const p = suggesting.pane;
        suggesting = null;
        if (panes.includes(p)) again(p);
    },
    data: msg => {
        awaiting = panes.find(p => p.id === msg.pane) || null;
        if (awaiting) awaiting.shown = {...msg, from: awaiting.sent};
    },
    traced: msg => {
        if (!traced) return;
        traced.spans = msg.spans;
        follow();
        repaint();
    },
    messages: msg => {
        const p = panes.find(p => p.id === msg.pane);
        seen.set(`${msg.layer} messages`, msg);
        if (p) items(p, msg);
    },
    saved: msg => {
        const how = el("details");
        how.append(el("summary", "how to run it"), el("pre", msg.use));
        $("saved").replaceChildren(el("div", `Saved ${msg.files.join(", ")}`, "received"), how);
    },
    exists: msg => { // (one click replaces it: nothing is asked again after, and a changed name asks anew)
        const yes = button(`Replace ${msg.name}`, () => { $("saved").replaceChildren(); shell.send({type: "save", name: msg.name, replace: true}); });
        yes.className = "danger";
        $("saved").replaceChildren(el("div", `${msg.name} is saved already.`, "received"), yes);
    },
    error: msg => {
        cut_search = 0;
        searched = false;
        asked.clear();
        for (const p of panes) p.waiting = 0;
        queue = [];
        restoring = false;
        $("note").textContent = msg.text;
        offered();
    },
};

const handle = msg => HEARD[msg.type]?.(msg);

function binary(buffer) {
    const p = awaiting;
    awaiting = null;
    if (!p || !p.shown) return;
    p.shown.buffer = buffer;
    seen.set(`${p.shown.layer} ${p.shown.plot}`, p.shown);
    p.waiting = 0;
    draw(p);
    if (p.dirty) { p.dirty = false; look_at(p); } // (what was asked for while this was on its way)
}

const here = () => shell.is("workbench");

// the chains of the file: its own and one for each burst system taken apart (Demodulate)
function tabs() {
    const names = state.tabs ?? [], was = $("chain-tabs").dataset.tab;
    if (was !== String(state.tab)) { $("chain-tabs").dataset.tab = state.tab; $("side-scroll").scrollTop = 0; }
    $("chain-tabs").hidden = names.length < 2;
    $("chain-tabs").replaceChildren(...names.map((name, i) => {
        const tab = el("div", undefined, i === state.tab ? "tab current" : "tab"), shown = button(name, () => { if (i !== state.tab) shell.send({type: "tab", tab: i}); });
        shown.setAttribute("role", "tab");
        shown.setAttribute("aria-selected", i === state.tab);
        shown.title = i === 0 ? "the file's own chain" : "this system's chain: its bursts cut out and the steps after them";
        tab.append(shown);
        if (i > 0) {
            const close = button("✕", () => shell.send({type: "tab_close", tab: i}));
            close.title = "close this chain";
            close.setAttribute("aria-label", `close ${name}`);
            tab.append(close);
        }
        return tab;
    }));
}

function header() {
    if (!here()) return;
    tabs();
    $("folder").textContent = state.file ?? "no file open";
    $("source").textContent = state.kind ? `holds ${state.kind}` : "";
    $("clock").textContent = "";
    $("counts").textContent = state.dest ? `saves to …/${state.dest.split(/[\\/]/).filter(Boolean).at(-1)}` : "";
    $("counts").title = state.dest ?? "";
}

function constellations() {
    const names = forms.symbol?.constellation?.names ?? [];
    $("mod").replaceChildren(...names.map(n => el("option", n)));
}

// ---- the chain: the file, then a card a step

// what a layer holds, in words
function gave(l, assumed = false) {
    let text = l.rep === "messages" || l.messages ? `${l.messages.toLocaleString()} ${l.bursts ? "bursts" : "messages"}`
        : `${l.count.toLocaleString()} ${l.rep}`;
    if (l.rep === "samples") text += ` · ${hz(l.Fs, "S/s")} · ${Number(l.sps.toPrecision(5))} a symbol${assumed ? " (assumed)" : ""}`;
    if (l.rep === "symbols") text += ` · ${hz(l.Fs, "Bd")}`;
    if (l.words) {
        const good = l.words.words - l.words.failed;
        text = `${l.words.failed ? "⚠" : "✓"} ${good}/${l.words.words} words · ${text}`;
    }
    return text;
}

// the sample rate of the file, and for samples the samples a symbol
function source_fields() {
    const first = state.layers[0], box = el("form", undefined, "fields rows");
    const field = (label, value, help) => {
        const row = el("label"), input = el("input");
        input.defaultValue = value;
        input.required = true;
        row.title = help;
        row.append(el("span", label), input);
        box.append(row);
        return input;
    };
    const fs = field(state.kind === "symbols" ? "Symbol rate [Hz]" : "Sample rate [Hz]", first.Fs, "in Hz: 2.4M, 48k");
    const sps = state.kind === "samples" ? field("Samples a symbol", first.sps, "a search of samples finds it") : null;
    // the part of a recording that is read: left as it is unless typed over
    const part = state.kind === "bits" ? [] : [["From [s]", state.start], ["Length [s]", first.count]].map(([label, n]) =>
        field(label, Number((n / first.Fs).toPrecision(6)), `of the file's ${Number((state.total / first.Fs).toPrecision(4))} s`));
    box.append(el("button", "Change"));
    box.addEventListener("submit", e => {
        e.preventDefault();
        const rate = number(fs.value), per = sps ? number(sps.value) : null;
        if (!(rate > 0) || (sps && !(per > 0))) { $("note").textContent = "a number above 0, as 2.4M"; return; }
        $("note").textContent = "";
        editing = null;
        const [start, seconds] = part.map(f => f.value === f.defaultValue ? null : number(f.value));
        if ([start, seconds].some(v => v !== null && !(v >= 0))) { $("note").textContent = "seconds, as 0.5"; return; }
        shell.send({type: "source", fs: rate, sps: per, start, seconds});
        chain();
    });
    return box;
}

// the first card: where the signal comes from. Open while nothing is, and to change it
function source_card() {
    const l = state.layers[0], open = !l || editing === 0;
    const row = el("div", undefined, `layer ${l && layer === 0 ? "chosen" : ""} ${l?.error ? "failed" : ""}`);
    const top = el("div", undefined, "title");
    const at = state.cf ? ` · ${Number((state.cf / 1e6).toFixed(4))} MHz` : "";
    top.append(el("strong", "Source"), el("span", `${state.file ?? "nothing open"}${at}`, "detail"));
    if (l) {
        const edit = button("✎", () => { editing = open ? null : 0; chain(); });
        edit.title = "another source, or its settings";
        top.append(edit);
    }
    row.append(top);
    if (l) {
        row.dataset.layer = 0;
        top.draggable = true; // (onto a view, as a step is)
        top.addEventListener("dragstart", e => { e.dataTransfer.setData("text/x-layer", "0"); e.dataTransfer.effectAllowed = "copy"; });
    }
    if (l) row.append(el("div", l.error ?? l.note ?? gave(l, state.assumed_sps), `gave ${l.error ? "warning" : "muted"}`));
    if (!shell.is("monitor")) { // (the Monitor has the card there, and keeps it)
        sourcebox.hidden = !open;
        rate.replaceChildren(...open && l && state.kind !== "bits" ? [source_fields()] : []);
        row.append(sourcebox);
    }
    if (l) {
        if (layer === 0) row.append(downloads(l, 0));
        plotting.keys(row);
        row.addEventListener("click", () => { layer = 0; chain(); look(); });
    }
    return row;
}

// the layers a chain goes through, in the order it goes: what a step gives is its stage (a step that turns samples to symbols
// is where the symbols begin)
const STAGES = [["samples", "Samples", "filter, shift, demodulate"], ["symbols", "Symbols", "timing, carrier, demap"],
                ["bits", "Bits", "decode, descramble, deframe"], ["messages", "Messages", "fields, checks, packets"]];
// (a chain of bursts has its bursts, as messages, at every layer: they are bits there, and are messages where a step reads them)
const stage_of = l => l.messages && !l.bursts || l.rep === "messages" ? "messages" : l.rep;
// the source and the step cards in a band for each stage reached, then the stages still to come
function bands(source, cards) {
    const l = state.layers[0];
    if (!l) return [source];
    const out = [];
    const put = (stage, node) => {
        let band = out.at(-1);
        if (band?.stage !== stage) out.push(band = {stage, nodes: []});
        band.nodes.push(node);
    };
    put(stage_of(l), source);
    cards.forEach((c, k) => put(state.layers[k + 1].preview ? out.at(-1).stage : stage_of(state.layers[k + 1]), c));
    const rows = out.map(({stage, nodes}) => {
        const [, name, hint] = STAGES.find(([k]) => k === stage) ?? [stage, stage, ""];
        const band = el("section", undefined, "band"), steps = nodes.length - (stage === out[0].stage && nodes[0] === source ? 1 : 0);
        band.dataset.stage = stage;
        const head = el("div", undefined, "band-head");
        head.append(el("strong", name), el("span", `${steps} step${steps === 1 ? "" : "s"}`, "muted"), el("small", hint, "muted"));
        band.append(head, ...nodes.flatMap((n, i) => i ? [el("div", "↓", "arrow muted"), n] : [n]));
        return band;
    });
    const reached = STAGES.findIndex(([k]) => k === out.at(-1).stage);
    for (const [stage, name, hint] of STAGES.slice(reached + 1)) {
        const next = el("div", undefined, "band band-next");
        next.dataset.stage = stage;
        next.append(el("strong", name), el("small", hint, "muted"));
        rows.push(next);
    }
    return rows;
}

function chain() {
    const at = document.activeElement?.closest?.("#chain .fields") ? document.activeElement.name : null;
    const held = sourcebox.contains(document.activeElement) && !at ? document.activeElement : null;
    const cards = state.layers.slice(1).map((l, k) => {
        const i = k + 1;
        if (l.preview) return tried(l, i);
        const near = i >= state.layers.length - 2 || i === layer || editing === i || l.error; // (the older steps are one line each)
        const row = el("div", undefined, `layer ${i === layer ? "chosen" : ""} ${l.error ? "failed" : ""} ${near ? "" : "compact"}`);
        row.dataset.layer = i;
        const top = el("div", undefined, "title");
        const [verb, detail] = parts(l.step);
        const change = "branch" in l.step ? el("span") : button("Edit", () => { editing = editing === i ? null : i; chain(); });
        const take = button("Remove", () => { $("note").textContent = ""; editing = null; shell.send({type: "remove", step: i - 1}); });
        take.className = "danger";
        change.title = "change its settings";
        take.title = "take it out of the chain";
        const found = String(l.step.comment ?? "").startsWith(FOUND); // (a search added it: the comment says so)
        const by = found ? "auto" : origins.get(JSON.stringify(l.step));
        const BY = {auto: "a search added it", picked: "picked by hand", profile: "from a profile", edited: "its settings were changed"};
        top.append(el("span", "⠿", "grip"), el("strong", `${i}  ${verb}`), ...(by ? [Object.assign(el("span", by, `badge ${by}`), {title: found ? l.step.comment : BY[by]})] : []),
            Object.assign(el("span", detail, "detail"), {title: detail}), change, take);
        row.append(top, el("div", l.error ?? l.note ?? gave(l), `gave ${l.error || (l.words && l.words.failed) ? "warning" : "muted"}`));
        drag(row, i - 1);
        row.addEventListener("contextmenu", e => {
            const n = chained(state.layers).length - 1, at = i - 1;
            context(e, [["Edit", () => { editing = editing === i ? null : i; chain(); }, "branch" in l.step],
                        ["Move up", () => shell.send({type: "move", step: at, to: at - 1}), at < 1],
                        ["Move down", () => shell.send({type: "move", step: at, to: at + 1}), at > n - 2],
                        ["Remove", () => { $("note").textContent = ""; editing = null; shell.send({type: "remove", step: at}); }]]);
        });
        if (i === layer) row.append(downloads(l, i));
        plotting.keys(row);
        row.addEventListener("keydown", e => { // (Alt and an arrow moves the step)
            const to = i - 1 + (e.key === "ArrowUp" ? -1 : 1);
            if (!e.altKey || !["ArrowUp", "ArrowDown"].includes(e.key) || to < 0 || to > chained(state.layers).length - 2) return;
            e.preventDefault();
            e.stopImmediatePropagation();
            shell.send({type: "move", step: i - 1, to});
        }, true);
        if (editing === i) {
            const settings = fields(l.step, step => { pending = "edited"; shell.send({type: "replace", step: i - 1, value: step}); });
            settings.addEventListener("click", e => e.stopPropagation());
            row.draggable = false;
            row.append(settings);
        }
        row.addEventListener("click", () => { layer = i; chain(); look(); });
        return row;
    });
    $("chain").replaceChildren(...bands(source_card(), cards));
    if (added) { // (the end of the chain: scrolled there, not the panel)
        added = false;
        $("next-panel").scrollTop = 0;
        $("side-scroll").scrollTop = $("chain").offsetTop + $("chain").offsetHeight - $("side-scroll").clientHeight + 16;
    }
    held?.focus();
    if (at) $("chain").querySelector(`.fields [name="${CSS.escape(at)}"]`)?.focus(); // (a change redraws the chain)
    $("nexts").hidden = !state.layers.length;
    $("profile-group").hidden = !state.layers.length;
    undoable();
    $("history").hidden = !state.layers.length;
    const empty = chained(state.layers).length < 2, failed = chained(state.layers).some(l => l.error);
    $("save-button").disabled = $("profile-download").disabled = empty || failed;
    $("save-hint").textContent = empty ? "Add a step first: there is nothing to save yet." : failed ? "A step has an error: take it back to save." : "";
    for (const p of panes) if (p.box) layers_of(p);
}

// the card of what is being tried: added, or thrown away
function tried(l, i) {
    const row = el("div", undefined, `layer preview ${i === layer ? "chosen" : ""}`), top = el("div", undefined, "title");
    const [verb, detail] = parts(l.step), more = l.preview.steps.length - 1;
    const accept = l.preview.found === null ? {type: "add", step: l.step} : {type: "apply", layer: l.preview.found};
    const accepted = () => { if (l.preview.found === null) pending = "picked"; shell.send(accept); };
    top.append(el("em", "Preview"), el("strong", verb), el("span", detail + (more ? ` (and ${more} before it)` : ""), "detail"),
        button("Add", () => { $("note").textContent = ""; accepted(); }),
        button("Discard", () => shell.send({type: "discard"})));
    row.append(top, el("div", gave(l), "gave muted"));
    row.addEventListener("click", () => { layer = i; chain(); look(); });
    plotting.keys(row);
    return row;
}

// what there is of a layer to keep (rpps.ui.download)
function downloads(l, i) {
    const box = el("div", undefined, "downloads"), of = () => ({layer: i});
    const give = (text, title, kind, params = of) => box.append(shell.downloader(text, title, kind, params));
    if (l.error) return box;
    if (l.rep === "bits" && l.count) give("bits", "the bits, packed into bytes", "bits");
    if (l.messages) {
        give("pcap", "its messages as packets, for Wireshark", "pcap");
        give("messages", "a JSON object a line", "messages");
    }
    if ((l.rep === "samples" || l.rep === "symbols") && l.count) {
        give("samples", "the whole layer as a SigMF recording, in a zip", "samples");
        if (traced?.spans[i]) give("selection", "the samples selected, as a SigMF recording", "samples",
            () => ({layer: i, first: traced.spans[i][0], stop: traced.spans[i][1]}));
    }
    return box;
}

const try_step = step => { $("note").textContent = ""; shell.send({type: "preview", step}); };

// a step dragged onto another takes its place
function drag(row, step) {
    row.draggable = true;
    row.addEventListener("dragstart", e => {
        e.dataTransfer.setData("text/x-step", String(step));
        e.dataTransfer.setData("text/x-layer", String(step + 1));
        e.dataTransfer.effectAllowed = "copyMove";
    });
    row.addEventListener("dragover", e => {
        if (!e.dataTransfer.types.includes("text/x-step")) return;
        e.preventDefault();
        row.classList.add("over");
    });
    row.addEventListener("dragleave", () => row.classList.remove("over"));
    row.addEventListener("drop", e => {
        const from = e.dataTransfer.getData("text/x-step");
        if (from === "") return;
        e.preventDefault();
        row.classList.remove("over");
        if (Number(from) !== step) { $("note").textContent = ""; editing = null; shell.send({type: "move", step: Number(from), to: step}); }
    });
}

// ---- the next step: what a search suggests, or one picked

// the strip over the panel: the stages, the one the chain is at marked, and how many steps each has (a click goes to its band)
function stages() {
    const end = last(), at = STAGES.findIndex(([k]) => k === stage_of(end)), count = {}, out = {};
    for (const l of chained(state.layers).slice(1)) count[stage_of(l)] = (count[stage_of(l)] ?? 0) + 1;
    for (const l of chained(state.layers)) out[stage_of(l)] = l.error ? "failed here" : l.note && !l.count ? l.note : gave(l); // (what the stage's last step gave)
    $("stages").replaceChildren(...STAGES.flatMap(([stage, name, hint], i) => {
        const pill = button("", () => $("chain").querySelector(`.band[data-stage="${stage}"]`)?.scrollIntoView({block: "nearest"}));
        pill.append(el("b", name), el("small", out[stage] ?? (i > at ? "not yet" : "—")));
        pill.className = `stage ${i < at ? "done" : i === at ? "now" : ""}`;
        pill.dataset.stage = stage;
        pill.title = `${name}: ${hint}${count[stage] ? ` (${count[stage]} step${count[stage] === 1 ? "" : "s"})` : ""}`;
        return i ? [el("span", "›", "muted"), pill] : [pill];
    }));
}

function adder() {
    const open = adding && state.layers.length > 0;
    $("adder").hidden = !open;
    $("stages").hidden = !state.layers.length;
    if (state.layers.length) stages();
    $("next").textContent = open ? "Close" : "+ Add next step";
    if (!state.layers.length) return;
    // (a layer that gives messages is read as messages, whatever else it holds)
    const end = last(), reads = end.messages ? "messages" : end.rep, [, help] = SEARCH[reads] ?? SEARCH.bits;
    const searching = state.searching || working?.what.startsWith("Search");
    const nothing = searching || !!working || !(end.count || end.messages) || !(reads in SEARCH);
    $("build").disabled = $("search").disabled = nothing;
    $("search").textContent = searching ? "searching…" : "Look for options";
    $("options-about").textContent = `looks for ${help}`;
    $("mod").hidden = end.rep !== "symbols";
    const found = state.found;
    $("found").replaceChildren(...(found === null ? [el("div", "not run yet", "muted")] :
        found.length === 0 ? [el("div", "nothing found: pick a step below", "muted")] :
        found.map((f, i) => {
            const row = el("div", undefined, "hit"), what = el("span", f.what);
            row.append(what);
            if (f.strength) {
                const strength = el("span", f.strength, f.strength === "strong" ? "received" : "warning");
                strength.title = `z ${f.z}`;
                row.append(strength);
            }
            if (f.steps.length) row.append(button(f.button, () => { $("note").textContent = ""; shell.send({type: "apply", layer: i}); }),
                button("Preview", () => { $("note").textContent = ""; shell.send({type: "preview", found: i}); }));
            else row.title = f.why || "";
            if (f.profile) {
                const open = button(`Open ${f.profile}`, () => { $("note").textContent = ""; pending = "profile"; shell.send({type: "open_found", layer: i}); });
                open.title = "that profile's chain, on this signal";
                const about = button("About", () => shell.part("profiles").about(f.profile));
                about.title = `what ${f.profile} does`;
                row.append(open, about);
            }
            if (!f.detail && !f.report) return row;
            const more = el("details");
            more.open = !!f.report; // (a report is what was asked for)
            more.append(el("summary", f.report ? "fields and check" : "what was measured", "muted"),
                        el("pre", f.report || f.detail));
            const both = el("div");
            both.append(row, more);
            return both;
        })));
}

// every step there is to pick for the last layer: one a definition, or one a kind that takes none
function entries() {
    const out = [], rep = state && state.layers.length ? last().rep : "bits";
    const verbs = new Map(); // verb -> the kinds of step that say it
    for (const kinds of Object.values(forms))
        for (const [kind, form] of Object.entries(kinds)) verbs.set(form.verb, (verbs.get(form.verb) ?? new Set()).add(kind));
    for (const [category, kinds] of Object.entries(forms)) {
        for (const [kind, form] of Object.entries(kinds)) {
            if (!form.on.includes(rep) || form.receive === false) continue; // (a step only a transmitter takes is not for a receiver)
            const step = {[category]: kind};
            if (form.names.length) for (const name of form.names) out.push({category, form, kind, step: {...step, [form.pick]: name}, detail: name});
            // (the kind's own name only tells apart steps that do the same in words)
            else out.push({category, form, kind, step, detail: verbs.get(form.verb).size > 1 ? kind : ""});
        }
    }
    const rank = e => { const i = FIRST.indexOf(e.form.verb); return i < 0 ? FIRST.length : i; };
    const ours = e => e.detail === state?.mod ? 0 : 1; // the constellation the chain names, ahead of the others
    const order = e => CATEGORIES.indexOf(e.category);
    return out.sort((a, b) => order(a) - order(b) || rank(a) - rank(b) || a.form.verb.localeCompare(b.form.verb) || ours(a) - ours(b)
        || a.detail.localeCompare(b.detail));
}

const GROUPS = {signal: "Signal", sync: "Synchronize", wave: "Demodulate", symbol: "Symbols", code: "Code", link: "Frames and packets"};
const loose = text => text.toLowerCase().replace(/[_/.,()-]+/g, " ");

// the steps that work on another kind of layer than the last (what they need), those matching the words typed
function other_layers(words) {
    const rep = state?.layers.length ? last().rep : "bits", seen = new Set(), out = [];
    for (const [category, kinds] of Object.entries(forms))
        for (const [kind, form] of Object.entries(kinds)) {
            if (form.on.includes(rep) || form.receive === false || seen.has(form.verb)) continue;
            if (!words.every(w => loose(`${form.verb} ${kind} ${form.about}`).includes(w))) continue;
            seen.add(form.verb);
            out.push({verb: form.verb, needs: form.on.join(" or ")});
        }
    return out.sort((a, b) => a.verb.localeCompare(b.verb));
}
function elsewhere_row(list, open) {
    const box = el("details", undefined, "elsewhere");
    box.open = open;
    box.append(el("summary", `Not for this layer (${list.length})`, "muted"),
        ...list.map(({verb, needs}) => { const r = el("div", undefined, "entry off"); r.append(el("span", verb), el("span", `needs ${needs}`, "muted")); return r; }));
    return box;
}

// a step as a row of the picker. `grouped`: it stands for the several definitions of its kind (a click lists them)
function entry_row(e, grouped, n) {
    const row = el("div", undefined, "entry");
    plotting.keys(row);
    if (grouped) {
        row.append(el("span", e.form.verb), el("span", `${n} to choose from…`, "muted"), about(e.form));
        row.addEventListener("click", () => { $("filter").value = `${e.form.verb} ${e.kind}`; picker(); $("filter").focus(); });
        return row;
    }
    row.append(el("span", e.form.verb), el("span", e.detail, "muted"));
    const asks = !e.form.pick && Object.keys(e.form.keys).length > 0; // (settings it must be asked for: its form has a Preview)
    row.addEventListener("click", () => {
        $("note").textContent = "";
        // a definition picked is a step already; anything else with settings is asked for them (a step's builder can
        // need one the schema does not mark: a low-pass its cutoff)
        const needs = Object.entries(e.form.keys).some(([name, key]) => key.required && !(name in e.step));
        if (!needs && !asks) { pick(e.step); return; }
        if (row.nextElementSibling?.tagName === "FORM") { row.nextElementSibling.remove(); return; }
        row.after(fields(e.step, pick, "Add", try_step));
    });
    const look_ = button("Preview", () => asks ? row.click() : try_step(e.step));
    look_.title = "see what it gives without adding it";
    row.append(look_, about(e.form));
    return row;
}

// what the chain's last step is usually followed by (counted over the shipped profiles), as picker entries
function usual(all) {
    const end = last(), at = chained(state.layers).length > 1 ? kindOf(end.step) : null;
    const key = at ? `${at.category} ${at.kind}` : "";
    const wanted = (usually[key] ?? []).map(([k]) => k);
    const seen = new Set(), out = [];
    for (const k of wanted) {
        const [category, kind] = k.split(" ");
        const e = all.find(x => x.category === category && x.kind === kind);
        if (e && !seen.has(k)) { seen.add(k); out.push(e); }
        if (out.length === USUAL) break;
    }
    return out;
}

const pick = step => { pending = "picked"; shell.send({type: "add", step}); };

function picker() {
    const words = loose($("filter").value).split(" ").filter(Boolean);
    const all = entries().filter(e => {
        const text = loose(`${e.form.verb} ${e.kind} ${e.detail} ${e.form.about}`);
        return words.every(w => text.includes(w));
    });
    // before anything is typed, a kind of step with several definitions is one row: a click lists them
    const many = new Map();
    for (const e of all) many.set(`${e.form.verb} ${e.kind}`, (many.get(`${e.form.verb} ${e.kind}`) || 0) + 1);
    const listed = words.length ? all : [...new Map(all.map(e => [`${e.form.verb} ${e.kind}`, e])).values()];
    const row_of = e => {
        const n = many.get(`${e.form.verb} ${e.kind}`);
        return entry_row(e, !words.length && n > 1, n);
    };
    const rows = listed.slice(0, words.length ? SHOWN : listed.length).map(row_of);
    for (let i = rows.length - 1; i >= 0; i--) // a heading over each category's first
        if (i === 0 || listed[i].category !== listed[i - 1].category) rows.splice(i, 0, el("div", GROUPS[listed[i].category], "group-name"));
    const likely = words.length ? [] : usual(listed);
    const elsewhere = other_layers(words);
    if (elsewhere.length) rows.push(elsewhere_row(elsewhere, words.length > 0));
    if (likely.length) rows.unshift(el("div", "Usually next", "group-name"), ...likely.map(row_of));
    if (words.length && all.length > SHOWN) rows.push(el("div", `${all.length - SHOWN} more: type to narrow`, "muted"));
    if (!all.length) rows.push(el("div", "no step matches", "muted"));
    $("picker").replaceChildren(...rows);
}

// the sentence under a step in the picker (the whole of it as the title)
function about(form) {
    const d = el("div", form.about, "about muted");
    d.title = form.about;
    return d;
}
// the settings of a step (see stepform.js). label: the button that gives them to `go`; without one, each change is applied as it is made
const fields = (step, go, label, trying) => stepform.form(step, kindOf(step), {go, label, trying, opened});

// ---- the views of the layers

// the layer's own chip: which one a view is of, in its stage's color, and whether it follows the chain's
function layers_of(p) {
    const select = p.box.querySelector(".pin"), follow = p.box.querySelector(".follow");
    if (!select) return; // (a pane with nothing to show yet)
    const {at, type} = resolve(p);
    select.replaceChildren(...state.layers.map((l, i) => {
        const about = l.rep === "samples" && l.Fs ? `${Number((l.Fs / 1e3).toPrecision(3))} kS/s` : stage_of(l);
        return Object.assign(el("option", `${i ? `${i} ${named(l.step)}` : "File"} · ${about}`), {value: String(i), disabled: !can(i, type)});
    }));
    select.value = String(at);
    select.dataset.stage = stage_of(state.layers[at]);
    follow.textContent = p.pin === null ? "following" : "pinned";
    follow.classList.toggle("on", p.pin !== null);
    follow.title = p.pin === null ? "shows the step chosen on the left, where that has this plot. Click to keep this view where it is"
                                  : "stays on this step whatever is chosen on the left. Click to follow the chain";
    const split = p.box.querySelector(".before-after");
    split.disabled = before_of(at, type) === null;
}

const rep_of = l => l.rep === "bits" && l.messages ? "read" : l.rep;
const can = (i, type) => VIEWS[rep_of(state.layers[i])].includes(type);
function best_for(type) {
    const all = state.layers.map((_, i) => i).filter(i => can(i, type));
    return all.length ? all[EARLIEST.has(type) ? 0 : all.length - 1] : null;
}
function why_not(type) {
    if (!state?.layers.length || best_for(type) !== null) return null;
    const kind = NEEDS.find(([rep]) => VIEWS[rep].includes(type));
    return kind[0] === "samples" && state.kind !== "samples" ? `this file holds ${state.kind}, and it needs samples` : kind[1];
}
// what a view shows now: {at: the layer, type: the plot, why: what it needs, where it can't be shown}
function resolve(p) {
    const chosen = p.pin === null || p.pin >= state.layers.length ? Math.min(layer, state.layers.length - 1) : p.pin;
    if (p.plot === null) {
        const views = VIEWS[rep_of(state.layers[chosen])];
        return {at: chosen, type: views[Math.min(panes.indexOf(p), views.length - 1)], why: null};
    }
    if (can(chosen, p.plot)) return {at: chosen, type: p.plot, why: null};
    const best = best_for(p.plot);
    return best === null ? {at: chosen, type: p.plot, why: why_not(p.plot)} : {at: best, type: p.plot, why: null};
}
function choose_plot(p, type) {
    const now = resolve(p), best = best_for(type);
    p.plot = type;
    if (best !== null && (p.pin === null ? PLACED.has(type) || !can(now.at, type) : !can(p.pin, type))) p.pin = best;
    keep();
    look_at(p);
}
// the layer before `at` that the same plot can be made of, to hold against it
function before_of(at, type) {
    for (let j = at - 1; j >= 0; j--) if (can(j, type)) return j;
    return null;
}
function before_after(p) {
    const {at, type} = resolve(p), j = before_of(at, type);
    if (j === null) return;
    p.plot = type;
    p.pin = at;
    const q = pane({plot: type, pin: j, spans: {...p.spans}, width: p.width, opts: structuredClone(p.opts)});
    docked.beside(q, p, "left");
    panes.splice(panes.indexOf(p), 0, q);
    boxed_up(q);
    docked.render();
    keep();
    look();
}
function lay_out(name) {
    const types = LAYOUTS[name];
    watched.disconnect();
    panes = types.map(plot => pane({plot, pin: state && PLACED.has(plot) ? best_for(plot) : null}));
    docked.restore({split: "row", sizes: [1, 1], kids: [{split: "column", sizes: [1, 1], kids: [0, 2]}, {split: "column", sizes: [1, 1], kids: [1, 3]}]});
    keep();
    build();
}
$("layouts").append(...Object.keys(LAYOUTS).map(name => Object.assign(el("option", name), {value: name})));
$("layouts").addEventListener("change", () => {
    if ($("layouts").value) lay_out($("layouts").value);
    $("layouts").value = "";
});

function select(options, value, go) {
    const s = el("select");
    s.append(...options.map(o => Object.assign(el("option", o), {value: o})));
    s.value = value;
    s.addEventListener("change", () => go(s.value));
    return s;
}

const layer_of = p => resolve(p).at;

// a pane that changes size is drawn again from what it holds; a raster, which asks for as much as fits, looks again
const watched = new ResizeObserver(entries => {
    for (const {target} of entries) {
        const p = panes.find(p => p.box?.children[1] === target);
        if (!p || !state || !p.shown?.buffer) continue;
        draw(p);
        if (p.type === "raster") look_at(p);
    }
});

function boxed_up(p) {
    p.id = next++;
    p.shown = p.type = p.rep = null;
    p.box = el("div", undefined, "pane");
    const body = el("div", undefined, "content");
    p.box.append(el("div", undefined, "toolbar"), body);
    p.waiting = 0;
    watched.observe(body);
    plotting.readout(body, (x, y, e) => pointed(p, e));
    p.box.addEventListener("dragover", e => {
        if (!e.dataTransfer.types.includes("text/x-layer")) return;
        e.preventDefault();
        p.box.classList.add("layer-over");
    });
    p.box.addEventListener("dragleave", e => { if (!p.box.contains(e.relatedTarget)) p.box.classList.remove("layer-over"); });
    p.box.addEventListener("drop", e => {
        const from = e.dataTransfer.getData("text/x-layer");
        if (from === "") return;
        e.preventDefault();
        e.stopPropagation();
        p.box.classList.remove("layer-over");
        const i = Number(from);
        if (!(i >= 0 && i < state.layers.length)) return;
        if (p.plot === null || !can(i, p.plot)) p.plot = VIEWS[rep_of(state.layers[i])][0];
        p.pin = i;
        keep();
        look_at(p);
    });
    p.box.addEventListener("pointerenter", () => { if (state?.layers.length) light(resolve(p).at); });
    p.box.addEventListener("pointerleave", () => light(null));
}
function light(i) {
    for (const row of $("chain").querySelectorAll("[data-layer]")) row.classList.toggle("watched", Number(row.dataset.layer) === i);
}
function build() {
    watched.disconnect();
    panes.forEach(boxed_up);
    docked.render();
    $("arrange").textContent = side_by_side ? "Stacked" : "Side by side";
    if (state) look();
}

// a pane's bar and body for a kind of layer and the view of it chosen
function frame(p, rep, type, why) {
    p.type = type;
    p.rep = rep;
    p.why = why;
    p.shown = null;
    p.waiting = 0;
    p.dirty = false;
    const [head, body] = p.box.children;
    const pin = el("select", undefined, "pin");
    pin.title = "the step this view is of";
    pin.addEventListener("change", () => { p.plot = type; p.pin = Number(pin.value); keep(); look_at(p); });
    const follow = button("", () => { p.plot = type; p.pin = p.pin === null ? resolve(p).at : null; keep(); look_at(p); });
    follow.className = "follow";
    const split = button("Before | after", () => before_after(p));
    split.className = "before-after";
    split.title = "this plot of the step before, beside this one";
    head.replaceChildren(docked.grip(p), plotmenu.opener(type, why_not, chosen => choose_plot(p, chosen)), pin, follow, split);
    const amount = (value, least, most, title, go) => {
        const input = el("input");
        input.type = "number";
        input.min = least;
        input.max = most;
        input.value = value;
        input.title = title;
        input.addEventListener("change", () => { go(Math.min(most, Math.max(least, Number(input.value) || value))); keep(); look_at(p); });
        head.append(input);
    };
    if (type === "raster" || type === "table") amount(p.width, 8, 8192, "bits a row: set it to a frame's length and its constant columns line up", v => { p.width = v; });
    if (type in p.spans) amount(p.spans[type], 16, 65536, `${rep} drawn`, v => { p.spans[type] = v; });
    p.sel = p.sl = p.edit = null;
    if (type === "slicer") slicer_bar(p, head);
    if (type === "iq" || type === "slicer") editor(p, head);
    if (type === "table") table_bar(p, head);
    if (type === "messages") messages_bar(p, head);
    p.unzoom = null;
    if (type === "spectrum" || type === "waterfall") {
        p.unzoom = button("Whole", () => { p.band = [0, 1]; p.tfrom = p.tspan = 0; look_at(p); });
        p.unzoom.title = "all of the band and time (a double click does it too)";
        p.unzoom.hidden = true;
        head.append(p.unzoom);
    }
    const turns = type === "constellation" && rep === "symbols";
    const picks = rep === "samples" && (type in BOXED || type === "file");
    if (turns) turner(p, head);
    else if (rep === "samples" && ["spectrum", "waterfall", "constellation"].includes(type)) head.append(inverter(p));
    if (PICTURED.has(type)) {
        const png = button("PNG", () => picture(p));
        png.title = "save this plot as a picture" + (type in MEASURES ? "; Shift-drag on it measures" : "");
        head.append(png);
    }
    measurable(p, body);
    const close = button("✕", () => {
        if (panes.length < 2) return;
        watched.unobserve(p.box.children[1]);
        panes = panes.filter(q => q !== p);
        for (const q of panes) if (q.type) q.plot ??= q.type; // (an unchosen plot goes by the view's place: these keep theirs)
        docked.render();
        keep();
    });
    close.title = "close this view";
    close.classList.add("dock-close");
    const max = docked.maximizer(p);
    max.classList.add("right");
    head.append(el("span", "", "muted where"), max, close);
    body.className = `content ${type}${turns ? " turns" : ""}${picks ? " picks" : ""}`;
    body.replaceChildren();
    body.title = "";
    body.ondblclick = type in BOXED ? e => p.unzoom.click() : null;
    body.onwheel = body.onpointerdown = body.onpointermove = body.onpointerup = null;
    if (why) {
        body.append(el("div", `${plotmenu.name(type)} ${why}`, "plot-needs muted"));
        layers_of(p);
        return;
    }
    if (type in BOXED) body.onwheel = e => zoom(e, p);
    if (type === "table") body.title = "click a bit to start a field, shift-click to end it; click a row's number to compare the others with it";
    if (type === "hex") pick_bytes(p, body);
    if (figures.has(type)) {
        figures.mount(p, body, {
            changed: () => { keep(); look_at(p); },
            again: () => look_at(p),
            menu: figure_actions,
            pick: {width: v => {
                for (const q of panes) {
                    q.width = Math.min(8192, Math.max(8, v));
                    (q.opts.columns ??= {}).width = String(v);
                    q.type = null; // (drawn again with it)
                }
                keep();
                look();
                $("note").textContent = `bits are laid out ${v.toLocaleString()} a row`;
            }},
        });
        if (type in p.spans) body.onwheel = e => wheel(e, p);
    } else if (!["hex", "messages", "table"].includes(type)) {
        body.append(el("canvas"));
        if (type === "iq" || type === "slicer") {
            body.title = "drag to pick a span to mute or delete" + (type === "slicer" ? "; drag the dashed line to move the threshold" : "");
            selectable(p, body);
        }
        if (type === "raster") {
            body.title = "scroll to move (shift: sideways), drag to select bits; the strip above is how far each column is from half ones";
            pick_cells(p, body);
        }
        if (type === "raster" || type in p.spans) {
            body.title = body.title || "scroll to move";
            body.onwheel = e => wheel(e, p);
        }
        if (turns) {
            body.title = "drag to rotate (it settles on a multiple of 45° close by); scroll to move";
            drag_turn(p, body);
        }
        if (picks) {
            body.title = "drag a box round a signal";
            drag_box(p, body);
        }
        if (type in BOXED) body.title = `${picks ? "drag a box round a signal; " : ""}scroll to zoom the frequencies (shift: move along them)` +
            (type === "waterfall" ? ", ctrl and scroll to zoom the time" : "");
    }
    layers_of(p);
}

// what a place or a stretch of a figure can be made: where the views begin, the selection, the part of the file read
const COUNTED = new Set(["symbol", "place", "sample"]); // axes that count the layer's items
function figure_actions(p, {axis, x, span, of}) {
    const at = layer_of(p), l = state.layers[at];
    const clock = axis.unit === "s" && axis.label === "time" && l.Fs;
    if (!clock && !COUNTED.has(axis.label)) return [];
    const item = v => Math.max(0, Math.round(clock ? v * l.Fs : v));
    const items = [["Set From here", () => {
        $("start").value = item(x);
        $("start").dispatchEvent(new Event("change"));
    }]];
    if (span) {
        items.push([`Select ${of}`, () => pick_span(p, at, item(span[0]), Math.max(item(span[1]), item(span[0]) + 1))]);
        if (clock && at === 0 && state.kind === "samples") items.push([`Read only ${of}`, () => {
            $("note").textContent = "";
            $("start").value = 0;
            shell.send({type: "source", fs: l.Fs, sps: null, start: state.start / l.Fs + span[0], seconds: span[1] - span[0]});
        }]);
    }
    return items;
}

// the time pointed at in a figure, across the waterfalls shown
figures.cursor(t => {
    document.querySelectorAll(".time-cursor").forEach(e => e.remove());
    if (t === null || !state) return;
    for (const p of panes) {
        if (!["waterfall", "file"].includes(p.type) || !p.shown?.buffer || !p.shown.count && p.type !== "file") continue;
        const Fs = state.layers[0].Fs;
        if (!Fs) continue;
        const y = share_at(p, t + state.start / Fs - (p.type === "file" ? 0 : state.start / Fs - looked().from));
        const r = p.box.children[1].getBoundingClientRect();
        if (!(y >= 0 && y <= 1) || !r.height) continue;
        const rule = el("div", undefined, "time-cursor");
        Object.assign(rule.style, {left: `${r.left}px`, width: `${r.width}px`, top: `${r.top + y * r.height}px`});
        document.body.append(rule);
    }
});
$("link-time").checked = figures.link();
$("link-time").addEventListener("change", () => figures.link($("link-time").checked));

// ---- the older views' plots: Shift-drag measures them as it does a figure, and each saves as a picture
const MEASURES = {
    spectrum: (p, a, b) => [`Δ frequency ${hz(Math.abs(offset_at(p, b.x) - offset_at(p, a.x)))}`],
    waterfall: (p, a, b) => [`Δ frequency ${hz(Math.abs(offset_at(p, b.x) - offset_at(p, a.x)))}`, `Δ time ${duration(Math.abs(seconds_at(p, b.y) - seconds_at(p, a.y)))}`],
    file: (p, a, b) => MEASURES.waterfall(p, a, b),
    iq: (p, a, b) => {
        const n = Math.round(Math.abs(b.x - a.x) * Math.max(0, p.shown.count - 1));
        return [`Δ ${n.toLocaleString()} ${p.rep}`, ...(p.shown.Fs ? [`Δ time ${duration(n / p.shown.Fs)}`] : [])];
    },
    slicer: (p, a, b) => MEASURES.iq(p, a, b),
};
const PICTURED = new Set([...Object.keys(MEASURES), "constellation"]);
function picture(p) {
    const from = p.box.children[1].querySelector("canvas");
    if (!from?.width) return;
    const out = Object.assign(document.createElement("canvas"), {width: from.width, height: from.height}), g = out.getContext("2d");
    g.fillStyle = getComputedStyle(document.body).getPropertyValue("--bg-dark");
    g.fillRect(0, 0, out.width, out.height);
    g.drawImage(from, 0, 0);
    Object.assign(document.createElement("a"), {href: out.toDataURL("image/png"), download: `${p.type}.png`}).click();
}
function measurable(p, body) {
    // (ahead of what else a drag does on the view, which keeps every drag without Shift)
    body.measure ??= (body.addEventListener("pointerdown", e => {
        const how = MEASURES[p.type];
        if (!how || !e.shiftKey || e.button || !p.shown?.buffer || !e.target.closest("canvas")) return;
        e.stopPropagation();
        e.preventDefault();
        const r = body.getBoundingClientRect();
        const share = ev => ({x: Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (ev.clientY - r.top) / r.height))});
        const a = share(e), frame_ = el("div", undefined, "measuring"), words = el("div", undefined, "measured");
        document.body.append(frame_, words);
        const move = ev => {
            const b = share(ev);
            Object.assign(frame_.style, {left: `${r.left + Math.min(a.x, b.x) * r.width}px`, top: `${r.top + Math.min(a.y, b.y) * r.height}px`,
                                         width: `${Math.abs(b.x - a.x) * r.width}px`, height: `${Math.abs(b.y - a.y) * r.height}px`});
            words.textContent = how(p, a, b).join("\n");
            Object.assign(words.style, {left: `${Math.min(ev.clientX + 14, window.innerWidth - words.offsetWidth - 4)}px`, top: `${Math.min(ev.clientY + 16, window.innerHeight - words.offsetHeight - 4)}px`});
            plotting.hide();
        };
        const done = () => {
            frame_.remove();
            words.remove();
            removeEventListener("pointermove", move, true);
            removeEventListener("pointerup", done, true);
            removeEventListener("pointercancel", done, true);
        };
        addEventListener("pointermove", move, true);
        addEventListener("pointerup", done, true);
        addEventListener("pointercancel", done, true);
        move(e);
    }, true), true);
}

function rotate(p, degrees, invert = false) {
    $("note").textContent = "";
    shell.send({type: "rotate", layer: layer_of(p), degrees, invert});
}

function inverter(p) {
    const b = button("Invert spectrum", () => rotate(p, 0, true));
    b.title = "conjugate: I and Q swapped, as a lower-sideband mixer gives them";
    return b;
}

// a constellation's own controls: a quarter turn either way, the angle, inversion, and the bits shown on its points
function turner(p, head) {
    const now = state.layers[layer_of(p)].turned ?? 0;
    const angle = el("input", undefined, "angle");
    angle.type = "number";
    angle.step = "any";
    angle.value = now;
    angle.title = "degrees counterclockwise these symbols are rotated by";
    angle.addEventListener("change", () => rotate(p, (Number(angle.value) || 0) - (state.layers[layer_of(p)].turned ?? 0)));
    const left = button("↶ 90°", () => rotate(p, 90)), right = button("↷ 90°", () => rotate(p, -90));
    left.title = "rotate counterclockwise";
    right.title = "rotate clockwise";
    const bits = el("select", undefined, "mapping");
    const option = (value, text) => { const o = el("option", text); o.value = value; return o; };
    bits.append(option("", "bits: the chain's"), option("-", "no bits"),
        ...(forms.symbol?.constellation?.names ?? []).map(n => option(n, `bits: ${n}`)));
    bits.value = p.bits;
    bits.title = "the bits each point becomes";
    bits.addEventListener("change", () => { p.bits = bits.value; keep(); look_at(p); });
    head.append(left, angle, right, inverter(p), bits);
}

// the plot turns under the pointer; letting go makes it a step
function drag_turn(p, body) {
    let from = null, by = 0;
    const angle = e => {
        const box = body.getBoundingClientRect();
        return Math.atan2(box.top + box.height / 2 - e.clientY, e.clientX - box.left - box.width / 2) * 180 / Math.PI;
    };
    body.onpointerdown = e => {
        if (!shell.online()) return;
        from = angle(e);
        by = 0;
        body.setPointerCapture(e.pointerId);
    };
    body.onpointermove = e => {
        if (from === null) return;
        by = ((angle(e) - from + 540) % 360) - 180;
        // (before a Rotate step the drag adds to that one: shown as it will come out)
        const at = layer_of(p), ahead = state.layers[at].turned === null ? state.layers[at + 1]?.turned : null;
        draw(p, by + (ahead ?? 0));
        p.box.querySelector(".where").textContent = `rotate ${Math.round(by)}°`;
    };
    body.onpointerup = () => {
        if (from === null) return;
        from = null;
        const near = Math.round(by / 45) * 45;
        by = Math.abs(by - near) <= 5 ? near : Math.round(by);
        if (by) rotate(p, by);
        else draw(p);
    };
}

// a box dragged round a signal is kept (**the boxes**): its band, and on a waterfall its time
function drag_box(p, body) {
    let from = null, box = null;
    const at = e => {
        const r = body.getBoundingClientRect();
        const y = p.type === "spectrum" ? null : Math.min(1, Math.max(0, (e.clientY - r.top) / r.height));
        return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y];
    };
    const span = to => [[Math.min(from[0], to[0]), Math.max(from[0], to[0])],
                        from[1] === null ? [0, 1] : [Math.min(from[1], to[1]), Math.max(from[1], to[1])]];
    body.onpointerdown = e => {
        if (e.button !== 0 || !shell.online() || !p.shown?.Fs) return;
        from = at(e);
        box = el("div", undefined, "box");
        body.append(box);
        body.setPointerCapture(e.pointerId);
    };
    body.onpointermove = e => {
        if (from === null) return;
        const [[left, right], [top, bottom]] = span(at(e));
        Object.assign(box.style, {left: `${100 * left}%`, width: `${100 * (right - left)}%`,
                                  top: `${100 * top}%`, height: `${100 * (bottom - top)}%`});
    };
    body.onpointerup = e => {
        if (from === null) return;
        const [[left, right], [top, bottom]] = span(at(e));
        from = null;
        box.remove();
        const [lo, hi] = p.shown.band ?? [0, 1], offset = x => (lo + x * (hi - lo) - 0.5) * p.shown.Fs;
        if ((right - left) * body.clientWidth < 4 || (p.type !== "spectrum" && (bottom - top) * body.clientHeight < 4)) return;
        const set = boxes_of(box_layer(p));
        const all_time = bottom - top >= 0.97 && !p.tfrom && !p.tspan;
        const time = p.type === "spectrum" || all_time ? null : [seconds_at(p, top), seconds_at(p, bottom)];
        set.items.push({low: offset(left), high: offset(right), time, drawn: true});
        list_boxes();
    };
}

function look() {
    for (const p of panes) look_at(p);
}

function look_at(p) {
    if (!state || !p.box) return;
    const body = p.box.children[1];
    if (!state.layers.length) {
        body.replaceChildren(el("div", "Choose a source, or drop a file of I/Q samples, symbols or bits on the page.", "muted"));
        p.type = null;
        return;
    }
    const {at, type, why} = resolve(p), l = state.layers[at], rep = rep_of(l);
    p.at = at;
    if (p.type !== type || p.rep !== rep || p.why !== why) frame(p, rep, type, why);
    else layers_of(p);
    if (why) return;
    const turned = p.box.querySelector(".angle");
    if (turned) turned.value = l.turned ?? 0;
    if (l.error) p.box.querySelector(".where").textContent = l.error;
    if (!shell.online()) { recall(p, at, type); return; }
    p.rows = null;
    if (type === "messages" || (type === "table" && l.messages)) { shell.send({type: "messages", pane: p.id, layer: at}); return; }
    // (one view of a pane at a time: a wheel or a drag asks faster than the server answers)
    if (p.waiting && performance.now() - p.waiting < ANSWER) { p.dirty = true; return; }
    const start = Math.max(0, first_shown() + p.tfrom);
    const count = type === "hex" ? 128 * 200 : type === "raster" ? p.width * Math.ceil((body.clientHeight || 400) / cell(p, body)) :
        type === "table" ? p.width * TABLE_ROWS : type === "waterfall" ? p.tspan : p.spans[type] ?? 0;
    const opts = type === "slicer" ? slicer_ask(p, at) : type in BOXED ? {band: p.band} : figures.has(type) ? {...p.opts[type], view: p.view ?? undefined} : undefined;
    if (p.unzoom) p.unzoom.hidden = plotting.whole(p.band) && !p.tfrom && !p.tspan;
    p.waiting = performance.now();
    p.sent = start;
    shell.send({type: "view", pane: p.id, layer: at, plot: type, start, count, mod: type === "constellation" ? p.bits : "", opts});
}

// a view without the server: what it last sent of it
function recall(p, at, type) {
    const told = type === "messages" || (type === "table" && state.layers[at].messages);
    const had = seen.get(`${at} ${told ? "messages" : type}`);
    if (told) {
        if (had) items(p, had);
        else p.box.children[1].replaceChildren();
    } else {
        p.shown = had ?? null;
        if (had) draw(p);
        else frame(p, p.rep, type);
    }
    if (!had) p.box.querySelector(".where").textContent = "not looked at before the server went";
}

const cell = (p, body) => Math.max(1, Math.min(12, Math.floor((body.clientWidth || 800) / p.width)));

function wheel(e, p) {
    if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return; // (sideways: the browser's own)
    if (!shell.online()) return;
    e.preventDefault();
    const total = state.layers.length ? state.layers[layer_of(p)].count : 0;
    const by = p.type === "raster" ? 8 * p.width : Math.ceil(p.spans[p.type] / 4);
    const to = first_shown() + p.tfrom + Math.sign(e.deltaY) * by;
    $("start").value = Math.max(0, Math.min(Math.max(0, total - 1), to));
    for (const q of panes) q.tfrom = 0;
    look();
}

// the wheel over a spectrum or waterfall: the frequencies about the pointer (shift or sideways: along them); with ctrl, a
// waterfall's time
function zoom(e, p) {
    if (!shell.online() || !p.shown?.band) return;
    e.preventDefault();
    const r = p.box.children[1].getBoundingClientRect(), by = e.deltaY || e.deltaX, grow = by > 0 ? 1.25 : 0.8;
    if (e.ctrlKey && p.type === "waterfall") {
        const total = state.layers[layer_of(p)].count, most = total - first_shown(), span = p.tspan || p.shown.span;
        const y = Math.min(1, Math.max(0, (e.clientY - r.top) / r.height));
        const wide = Math.min(most, Math.max(1024, Math.round(span * grow)));
        const from = Math.max(first_shown(), Math.min(total - wide, Math.round(p.shown.from + y * (span - wide))));
        p.tspan = wide >= most ? 0 : wide;
        p.tfrom = p.tspan ? from - first_shown() : 0;
    } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        p.band = plotting.panned(p.band, Math.sign(by) / 8);
    } else {
        p.band = plotting.zoomed(p.band, (e.clientX - r.left) / r.width, grow);
    }
    look_at(p);
}

function draw(p, turn = 0) {
    if (!p.shown || p.shown.plot !== p.type) return; // (the view was changed since it was asked for)
    const l = state.layers[p.shown.layer];
    if (!l) return;
    const where = p.box.querySelector(".where"), body = p.box.children[1];
    if (figures.has(p.type)) {
        where.textContent = l.error ?? "";
        const span = selected(p);
        figures.draw(p, body, p.shown.buffer, span && {span, fs: l.Fs});
        return;
    }
    if (p.type === "hex" || p.type === "raster") {
        const {count, start, total, buffer} = p.shown;
        where.textContent = l.error ?? (count ? `bits ${start} to ${start + count} of ${total}` : `no bits (of ${total})`);
        if (p.type === "hex") hex(p, body, new Uint8Array(buffer), start, count);
        else raster(p, body, new Uint8Array(buffer), start, count);
        return;
    }
    if (p.type === "table") {
        const {count, start, total, buffer} = p.shown;
        p.said = l.error ?? (count ? `bits ${start} to ${start + count} of ${total}` : `no bits (of ${total})`);
        const bytes = new Uint8Array(buffer), width = p.width, rows = [];
        for (let i = 0; i < count; i += width) {
            const row = new Uint8Array(Math.min(width, count - i));
            for (let k = 0; k < row.length; k++) row[k] = (bytes[(i + k) >> 3] >> (7 - ((i + k) & 7))) & 1;
            rows.push(row);
        }
        table(p, body, rows, start / width);
        return;
    }
    const canvas = body.querySelector("canvas");
    canvas.width = body.clientWidth;
    canvas.height = body.clientHeight;
    const g = canvas.getContext("2d"), style = getComputedStyle(document.body);
    const color = name => style.getPropertyValue(`--${name}`);
    g.font = "11px monospace";
    const {count, start, total, buffer} = p.shown;
    where.textContent = l.error ?? (count ? "" : `nothing to draw`);
    if (!count || !canvas.width || !canvas.height) return;
    PLOTS[p.type](p, g, canvas.width, canvas.height, buffer, color, turn);
    if (p.type in p.spans) where.textContent = `${l.rep} ${start} to ${start + count} of ${total}`;
    if (p.type === "iq" || p.type === "slicer") { marked(p, g, canvas.width, canvas.height, color); traced_on(p, g, canvas.width, canvas.height, color); }
    if (p.type === "waterfall" || p.type === "file") traced_time(p, g, canvas.width, canvas.height, color);
    boxed(p);
}

// the center [Hz] a pane's plot is of, where it is the source's own and the source says one; else offsets are shown
const center = p => p.shown.layer === 0 ? state.cf ?? 0 : 0;
const offset_at = (p, k) => { // the offset [Hz] a fraction k of the way across the plot
    const [lo, hi] = p.shown.band ?? [0, 1];
    return (lo + k * (hi - lo) - 0.5) * (p.shown.Fs ?? 1);
};
const across = (p, k) => { // and as words
    const f = center(p) + offset_at(p, k);
    return center(p) ? `${Number((f / 1e6).toFixed(plotting.whole(p.shown.band) ? 4 : 6))} MHz` : hz(f);
};

const ANSWER = 5000; // ms a view asked for is waited on before it is asked again
// ---- the boxes: round the signals, drawn by hand or found by a survey

// A box is a band [Hz from the center] and a time [seconds of the file; null: all of it] of a layer's samples. They are
// kept while those samples are the same ones: cut one out, go back, and the others are still there
const BOXED = {spectrum: false, waterfall: true}; // the views a survey is of: whether they show time
const first_shown = () => Math.max(0, Math.floor(Number($("start").value) || 0));
const samples_of = k => JSON.stringify([state.cf, state.layers[0].Fs, ...state.layers.slice(1, k + 1).map(l => l.step)]);
const box_layer = p => p.type === "file" ? 0 : p.shown.layer; // (the whole file's waterfall is of the input)

function boxes_of(layer) {
    const key = samples_of(layer);
    if (!kept.has(key)) kept.set(key, {layer, items: []});
    return kept.get(key);
}

// the boxes of the chain as it is, in the order they are numbered
const listed = () => [...kept].filter(([key, set]) => set.layer < state.layers.length && samples_of(set.layer) === key)
    .sort(([, a], [, b]) => a.layer - b.layer)
    .flatMap(([, set]) => set.items.map(box => ({set, box})));

// the part of the file looked at, which the layers' samples come from
const looked = () => ({from: state.start / state.layers[0].Fs, length: state.layers[0].count / state.layers[0].Fs});

// the samples of its layer a pane's waterfall shows, as shares of all of them
const window_of = p => {
    const count = state.layers[p.shown.layer].count || 1;
    return [Math.min(0.999, p.shown.from / count), Math.max(1e-6, (p.shown.span ?? count) / count)];
};

// the time [s] a share of the way down a pane's waterfall, and the share of the way down a time is
function seconds_at(p, y) {
    if (p.type === "file") return y * state.total / p.shown.Fs;
    const {from, length} = looked(), [top, tall] = window_of(p);
    return from + (top + y * tall) * length;
}

function share_at(p, seconds) {
    if (p.type === "file") return seconds * p.shown.Fs / state.total;
    const {from, length} = looked(), [top, tall] = window_of(p);
    return ((seconds - from) / length - top) / tall;
}

function survey() {
    let any = false;
    for (const p of panes) {
        if (!p.box || !(p.type in BOXED) || p.rep !== "samples") continue;
        any = true;
        const at = layer_of(p), start = first_shown();
        if (asked.has(at)) continue; // (one at a time: the next change asks again)
        asked.set(at, {start, ...looked()});
        shell.send({type: "survey", layer: at, start});
    }
    return any;
}

// what a survey found takes the place of what the last one of those samples did; the boxes drawn stay
let hand_read = null; // (a function, while "Add signal…" waits for a survey to read a continuous signal off)
function surveyed(layer, {start, from, length}, found) {
    const set = boxes_of(layer), top = Math.min(1, start / (state.layers[layer].count || 1));
    const seconds = share => from + (top + share * (1 - top)) * length;
    set.items = [...set.items.filter(box => box.drawn), ...found.map(s => ({
        low: s.low, high: s.high, snr: s.snr, baud: s.baud,
        time: (s.from <= 0.01 && s.to >= 0.99) ? null : [seconds(s.from), seconds(s.to)]}))];
    $("surveyed").textContent = `${found.length} signal${found.length === 1 ? "" : "s"} found`;
    list_boxes();
    if (hand_read) { const read = hand_read; hand_read = null; read(set.items.filter(box => !box.drawn)); }
}

// a box taken out as steps (the server's `cut`). One a survey found is given some room round it
function cut_out({set, box}, search = false) {
    if (!shell.online()) return;
    cut_search = search ? 1 : 0; // (the search follows once the cut is done: said, then idle)
    const whole = set.layer === 0, room = box.drawn ? 0 : 0.1;
    const wider = ([low, high]) => [low - room * (high - low), high + room * (high - low)];
    const [f_low, f_high] = wider([box.low, box.high]);
    let [t_low, t_high] = [0, 1];
    if (box.time) {
        const {from, length} = whole ? {from: 0, length: state.total / state.layers[0].Fs} : looked();
        [t_low, t_high] = wider(box.time).map(t => (t - from) / length);
    }
    $("note").textContent = "";
    editing = null;
    shell.send({type: "cut", layer: set.layer, whole, f_low, f_high, t_low, t_high});
}

function drop_box({set, box}) {
    set.items = set.items.filter(b => b !== box);
    list_boxes();
}

const {duration} = plotting;

// where a box is, in words
function told({set, box}) {
    const middle = (box.low + box.high) / 2, cf = set.layer === 0 ? state.cf : null;
    return [cf ? `${Number(((cf + middle) / 1e6).toFixed(4))} MHz` : hz(middle), `${hz(box.high - box.low)} wide`,
        box.time && `${duration(box.time[0])} for ${duration(box.time[1] - box.time[0])}`,
        box.snr !== undefined && box.snr !== null && `SNR ${box.snr.toFixed(0)} dB`,
        box.baud && hz(box.baud, "Bd")].filter(Boolean).join(", ");
}

function list_boxes() {
    const all = state?.layers.length ? listed() : [];
    const drawn = panes.some(p => p.box && (p.type in BOXED || p.type === "file") && p.rep === "samples");
    $("marked").hidden = !all.length || !drawn; // (a raster or a hex dump has no boxes to draw)
    $("marked-count").textContent = `${all.length} box${all.length === 1 ? "" : "es"}`;
    $("marked-list").replaceChildren(...all.map((entry, i) => {
        const row = el("li");
        const where = entry.set.layer ? ` (layer ${entry.set.layer})` : "";
        const cut = button("Cut out", () => cut_out(entry)), drop = button("✕", () => drop_box(entry));
        const search = button("Search", () => cut_out(entry, true));
        search.title = "cut it out, then search for what comes next";
        drop.title = "remove this box";
        row.append(el("b", String(i + 1)), el("span", told(entry) + where), cut, search, drop);
        return row;
    }));
    panes.forEach(p => p.box && boxed(p));
}

const box_actions = entry => [
    ["Cut out", "make the box the start of the chain: its band, and its time", () => cut_out(entry)],
    ["Cut out and search", "cut it out, then search for what comes next", () => cut_out(entry, true)],
    ["Measure", "say where it is and how wide", () => { $("note").textContent = told(entry); }],
    ["Delete", "take the box away", () => drop_box(entry)]];

// what to do with a box, beside it
function menu(frame, entry) {
    const was = frame.querySelector(".boxmenu");
    document.querySelectorAll(".boxmenu").forEach(m => m.remove());
    if (was) return;
    const gone = e => {
        if (e.type === "keydown" ? e.key !== "Escape" : e.target.closest?.(".boxmenu, .signal > button")) return; // (a label toggles it itself)
        document.querySelectorAll(".boxmenu").forEach(m => m.remove());
        for (const k of ["pointerdown", "keydown"]) removeEventListener(k, gone, true);
    };
    setTimeout(() => { for (const k of ["pointerdown", "keydown"]) addEventListener(k, gone, true); });
    const close = act => () => { document.querySelectorAll(".boxmenu").forEach(m => m.remove()); removeEventListener("pointerdown", gone, true); removeEventListener("keydown", gone, true); act(); };
    const list = el("div", undefined, "boxmenu");
    for (const [text, title, act] of box_actions(entry)) {
        const b = button(text, close(act));
        b.title = title;
        b.addEventListener("pointerdown", e => e.stopPropagation());
        list.append(b);
    }
    list.addEventListener("pointerdown", e => e.stopPropagation());
    frame.append(list);
}

function boxed(p) {
    const body = p.box.children[1];
    body.querySelectorAll(".signal").forEach(b => b.remove());
    if (!(p.type in BOXED || p.type === "file") || p.rep !== "samples" || !p.shown?.Fs || !state.layers[p.shown.layer]) return;
    const percent = share => 100 * Math.min(1, Math.max(0, share));
    listed().forEach((entry, i) => {
        const {set, box} = entry;
        if (set.layer !== box_layer(p)) return;
        const [top, bottom] = box.time && p.type !== "spectrum" ? box.time.map(t => share_at(p, t)) : [0, 1];
        const [lo, hi] = p.shown.band ?? [0, 1], x = f => (f / p.shown.Fs + 0.5 - lo) / (hi - lo);
        if (bottom <= 0 || top >= 1 || x(box.high) <= 0 || x(box.low) >= 1) return; // (outside what is shown)
        const frame = el("div", undefined, box.drawn ? "signal drawn" : "signal");
        const left = percent(x(box.low));
        Object.assign(frame.style, {left: `${left}%`, width: `${percent(x(box.high)) - left}%`,
                                    top: `${percent(top)}%`, height: `${percent(bottom) - percent(top)}%`});
        const name = button(`${i + 1} · ${hz(box.high - box.low)}`, () => menu(frame, entry));
        name.title = `${told(entry)}: click for what to do with it (right-click: the same)`;
        name.addEventListener("pointerdown", e => e.stopPropagation()); // (not the start of a box dragged)
        frame.addEventListener("contextmenu", e => context(e, box_actions(entry).map(([text, , act]) => [text, act])));
        if (left > 75) name.classList.add("leftward"); // (its words stay within the plot)
        frame.append(name);
        body.append(frame);
    });
}

// what of a layer is selected, where this pane shows it: [first, stop) or null
const selected = p => traced?.spans[p.shown?.layer ?? layer_of(p)] ?? null;

function hex(p, body, bytes, start) {
    const span = selected(p), lines = [];
    for (let i = 0; i < bytes.length; i += 16) {
        const row = [...bytes.slice(i, i + 16)], line = el("div"), text = [];
        line.append(`${String(start + 8 * i).padStart(8)}  `);
        row.forEach((b, k) => {
            const at = start + 8 * (i + k), cell = el("span", b.toString(16).padStart(2, "0"), "h");
            cell.dataset.at = at;
            if (span && at < span[1] && at + 8 > span[0]) cell.classList.add("sel");
            line.append(cell);
        });
        for (const b of row) text.push(b >= 32 && b < 127 ? String.fromCharCode(b) : ".");
        line.append(`${"   ".repeat(16 - row.length)} ${text.join("")}`);
        lines.push(line);
    }
    body.replaceChildren(...lines);
}

// bytes of a hex dump selected by a click or a drag across them
function pick_bytes(p, body) {
    body.onpointerdown = e => {
        const from = e.target.dataset?.at;
        if (from === undefined || e.button !== 0) return;
        e.preventDefault();
        body.onpointerup = up => {
            body.onpointerup = null;
            const to = Number(up.target.dataset?.at ?? from);
            pick_span(p, p.shown.layer, Math.min(Number(from), to), Math.max(Number(from), to) + 8);
        };
    };
}

const STRIP = 24; // pixels of a raster's strip of column biases

function raster(p, body, bytes, start, count) {
    const bit = i => (bytes[i >> 3] >> (7 - (i & 7))) & 1;
    const canvas = body.querySelector("canvas"), width = p.width, size = cell(p, body), strip = STRIP;
    canvas.width = Math.max(body.clientWidth, width * size); // (a row wider than the pane scrolls: none of it is cut off)
    canvas.height = body.clientHeight - (canvas.width > body.clientWidth ? 16 : 0);
    const g = canvas.getContext("2d"), style = getComputedStyle(document.body);
    const ones = new Float64Array(width), seen = new Float64Array(width);
    g.fillStyle = style.getPropertyValue("--text");
    for (let i = 0; i < count; i++) {
        const x = i % width, y = Math.floor(i / width), v = bit(i);
        ones[x] += v;
        seen[x]++;
        if (v) g.fillRect(x * size, strip + y * size, size, size);
    }
    const span = selected(p);
    if (span) { // (over the bits, so both of their values take the tint)
        g.fillStyle = style.getPropertyValue("--success");
        g.globalAlpha = 0.6;
        for (let i = Math.max(0, span[0] - start); i < Math.min(count, span[1] - start); i++)
            g.fillRect((i % width) * size, strip + Math.floor(i / width) * size, size, size);
        g.globalAlpha = 1;
    }
    // a column that is mostly one value stands out: a marker, a header's constant bits
    g.fillStyle = style.getPropertyValue("--info");
    for (let x = 0; x < width; x++) {
        if (!seen[x]) continue;
        const bias = Math.abs(ones[x] / seen[x] - 0.5) * 2;
        g.fillRect(x * size, strip - 2 - bias * (strip - 4), size, bias * (strip - 4));
    }
}

// the bit of a raster under the pointer: [its place in the layer, its column], or null
function cell_at(p, e) {
    const body = p.box.children[1], canvas = body.querySelector("canvas");
    if (!canvas || !p.shown) return null;
    const r = canvas.getBoundingClientRect(), size = cell(p, body);
    const x = Math.floor((e.clientX - r.left) / size), y = Math.floor((e.clientY - r.top - STRIP) / size), i = y * p.width + x;
    return x < 0 || x >= p.width || y < 0 || i >= p.shown.count ? null : [p.shown.start + i, x];
}

function pick_cells(p, body) {
    body.onpointerdown = e => {
        const from = cell_at(p, e);
        if (!from || e.button !== 0) return;
        body.setPointerCapture(e.pointerId);
        body.onpointerup = up => {
            body.onpointerup = null;
            const to = cell_at(p, up) ?? from;
            pick_span(p, p.shown.layer, Math.min(from[0], to[0]), Math.max(from[0], to[0]) + 1);
        };
    };
}

// the largest distance from 0 all but the farthest 0.5% are within
function reach(v) {
    const far = Float32Array.from(v, Math.abs).sort();
    return far[Math.floor(0.995 * (far.length - 1))] * 1.15 || 1;
}

function line(g, count, x, y) {
    g.beginPath();
    for (let i = 0; i < count; i++) i ? g.lineTo(x(i), y(i)) : g.moveTo(x(i), y(i));
    g.stroke();
}

// ---- a span dragged on a trace of samples: muted, deleted, or all there is but it

const sample_at = (p, x, w) => p.shown.start + Math.round(Math.max(0, Math.min(1, x / w)) * Math.max(0, p.shown.count - 1));

function selectable(p, body) {
    body.onpointerdown = e => {
        if (!p.shown || e.button !== 0 || !p.shown.count) return;
        const r = body.querySelector("canvas").getBoundingClientRect();
        if (p.type === "slicer" && p.sl.line !== undefined && Math.abs(e.clientY - r.top - p.sl.line) < 6) {
            // (the threshold is dragged, not a span)
            body.setPointerCapture(e.pointerId);
            let last = 0;
            body.onpointermove = ev => {
                p.sl.threshold.value = String(Number(p.sl.value_at(ev.clientY - r.top).toPrecision(4)));
                if (performance.now() - last > 80) { last = performance.now(); look_at(p); }
            };
            body.onpointerup = () => { body.onpointermove = body.onpointerup = null; look_at(p); };
            return;
        }
        const from = sample_at(p, e.clientX - r.left, r.width);
        let moved = false;
        body.setPointerCapture(e.pointerId);
        body.onpointermove = ev => {
            if (!moved && Math.abs(ev.clientX - e.clientX) < 4) return; // (a click is not a span)
            moved = true;
            const to = sample_at(p, ev.clientX - r.left, r.width);
            p.sel = [Math.min(from, to), Math.max(from, to)];
            draw(p);
        };
        body.onpointerup = () => {
            body.onpointermove = body.onpointerup = null;
            if (!moved) { p.sel = null; unselect(); }
            else pick_span(p, p.shown.layer, p.sel[0], p.sel[1] + 1);
            draw(p);
        };
    };
}

function editor(p, head) {
    const note = el("span", "drag across the trace to pick a span", "muted");
    const erase = (delete_, keep) => () => {
        if (!p.sel || !p.shown) return;
        const [a, b] = p.sel;
        const spans = keep ? [[0, a], [b + 1, null]].filter(([x, y]) => y === null || y > x) : [[a, b + 1]];
        $("note").textContent = "";
        shell.send({type: "erase", layer: p.shown.layer, spans, delete: delete_});
    };
    const buttons = [button("Mute", erase(false, false)), button("Delete", erase(true, false)), button("Keep only", erase(true, true))];
    buttons[0].title = "set the span to zero: a step (Erase), so it is kept in the profile";
    buttons[1].title = "take the span out of the signal";
    buttons[2].title = "take out everything but the span";
    // the span as time cursors: what it lasts, and, divided into symbols, the rate they would have
    const parts = el("input");
    parts.type = "number";
    parts.min = 1;
    parts.value = 1;
    parts.className = "parts";
    parts.title = "the symbols the span holds: lines are drawn between them";
    parts.addEventListener("input", () => draw(p));
    const label = el("label", "÷ ");
    label.append(parts);
    const period = () => p.sel ? (p.sel[1] - p.sel[0]) / Math.max(1, Math.round(Number(parts.value) || 1)) : 0;
    const use = button("Use as samples a bit", () => {
        if (!period() || !p.sl) return;
        p.sl.sps.value = String(Number(period().toPrecision(6)));
        look_at(p);
    });
    use.hidden = p.type !== "slicer";
    p.edit = {note, buttons: [...buttons, use], parts, period};
    head.append(...buttons, label, use, note);
}

// the span picked, drawn over a trace, and what the editor may do with it
function marked(p, g, w, h, color) {
    const e = p.edit;
    if (e) {
        let said = "drag across the trace to pick a span";
        if (p.sel) {
            const n = p.sel[1] - p.sel[0], Fs = p.shown.Fs, parts = Math.max(1, Math.round(Number(e.parts.value) || 1));
            said = `${p.sel[0]} to ${p.sel[1]}: ${n} ${p.rep}` + (Fs && n ? `, ${duration(n / Fs)}, ${hz(Fs / n)}` : "") +
                (parts > 1 && n ? `; each ${Number(e.period().toPrecision(6))} ${p.rep}` + (Fs ? `, ${hz(Fs / e.period(), "Bd")}` : "") : "");
        }
        e.note.textContent = said;
        for (const b of e.buttons) b.disabled = !p.sel || !shell.online();
    }
    if (!p.sel || !p.shown) return;
    const {start, count} = p.shown, n = Math.max(1, count - 1), x = i => (i - start) / n * w;
    g.globalAlpha = 0.25;
    g.fillStyle = color("warning");
    g.fillRect(x(p.sel[0]), 0, Math.max(2, x(p.sel[1]) - x(p.sel[0])), h);
    g.globalAlpha = 1;
    const parts = Math.round(Number(e?.parts.value) || 1);
    if (parts < 2 || (x(p.sel[1]) - x(p.sel[0])) / parts < 3) return;
    g.strokeStyle = color("warning");
    for (let k = 0; k <= parts; k++) line(g, 2, () => x(p.sel[0] + k * e.period()), i => i * h);
}

// what is selected elsewhere, over a trace
function traced_on(p, g, w, h, color) {
    const span = selected(p);
    if (!span || !p.shown || (p.sel && traced.pane === p)) return; // (the pane it was dragged on draws its own)
    const {start, count} = p.shown, x = i => (i - start) / Math.max(1, count - 1) * w;
    if (x(span[1]) < 0 || x(span[0]) > w) return;
    g.globalAlpha = 0.25;
    g.fillStyle = color("success");
    g.fillRect(x(span[0]), 0, Math.max(2, x(span[1] - 1) - x(span[0])), h);
    g.globalAlpha = 1;
}

// and over a waterfall, across it
function traced_time(p, g, w, h, color) {
    let top, bottom;
    if (p.type === "file") { // (of the input, at its place in the whole file)
        const span = traced?.spans[0];
        if (!span) return;
        [top, bottom] = span.map(n => (state.start + n) / state.total);
    } else {
        const span = selected(p);
        if (!span || !p.shown.span) return;
        [top, bottom] = span.map(n => (n - p.shown.from) / p.shown.span);
    }
    if (bottom < 0 || top > 1) return;
    g.strokeStyle = color("success");
    g.lineWidth = 2;
    g.strokeRect(1, top * h, w - 2, Math.max(2, (bottom - top) * h));
    g.lineWidth = 1;
}

// ---- the selection: a span of one layer, shown where it is in every other (the server's `trace`)

// ask where [first, stop) of a layer is in the rest; `pane`: the one it was made in, which is not moved
function pick_span(pane, layer, first, stop, message = null) {
    if (!state || layer >= chained(state.layers).length || !shell.online()) return;
    traced = {pane, layer, message, spans: message === null ? {[layer]: [first, stop]} : {}};
    shell.send(message === null ? {type: "trace", layer, first, stop} : {type: "trace", layer, message});
    repaint();
}

function unselect() {
    if (!traced) return;
    traced = null;
    for (const p of panes) p.sel = p.picked = null;
    repaint();
}

function selection_said() {
    const box = $("selection");
    box.hidden = !traced;
    if (!traced) return;
    const at = Object.entries(traced.spans).filter(([i]) => state.layers[i]).map(([i, [a, b]]) => {
        const l = state.layers[i];
        return {rep: l.rep, text: `${l.rep} ${a}–${b} (${b - a}${l.Fs && l.rep === "samples" ? `, ${duration((b - a) / l.Fs)}` : ""})`};
    });
    const last = new Map(at.map(s => [s.rep, s.text])); // (the latest layer of each kind)
    box.firstElementChild.textContent = box.title = last.size ? `selected: ${[...last.values()].join(" · ")}` : "selected: not traced to other layers";
}

// the views that don't hold the selection are moved to it
function follow() {
    const BEFORE = {raster: p => p.width, table: p => p.width, hex: () => 128};
    for (const p of panes) {
        if (p === traced.pane || !p.shown || !p.box || (p.type === "table" && p.msgs)) continue;
        const span = selected(p);
        const count = p.type === "waterfall" ? (p.tspan ? p.shown.span : null) : p.type in p.spans || p.type in BEFORE ? p.shown.count : null;
        if (!span || count === null) continue;
        const from = p.type === "waterfall" ? p.shown.from : p.shown.start;
        if (span[0] < from + count && span[1] > from) continue;
        const step = BEFORE[p.type]?.(p);
        const to = step ? Math.floor(span[0] / step) * step - step : span[0] - Math.floor(count / 4);
        p.tfrom = Math.max(0, to) - first_shown();
        look_at(p);
    }
}

function repaint() {
    if (!state) return;
    for (const p of panes) {
        if (!p.box) continue;
        if (p.type === "messages" || (p.type === "table" && p.msgs)) { if (p.msgs) listed_in(p); }
        else if (p.shown?.buffer) draw(p);
    }
    selection_said();
    chain(); // (the selected samples are one of what a card gives to keep)
}

// ---- the slicer: a demodulated signal read as bits by hand

function slicer_bar(p, head) {
    const number = (title, text) => {
        const input = el("input");
        input.type = "number";
        input.step = "any";
        input.title = title;
        input.style.width = "7em";
        input.addEventListener("change", () => look_at(p));
        const label = el("label", `${text} `);
        label.append(input);
        head.append(label);
        return input;
    };
    const mode = el("select");
    mode.title = "what the samples are read as";
    mode.addEventListener("change", () => { p.sl.offset.value = p.sl.threshold.value = ""; look_at(p); });
    head.append(mode);
    const sps = number("samples a bit: the layer's own where empty", "per bit");
    const offset = number("where the first bit is decided, in samples of the layer: where the eye is most open where empty", "first at");
    const threshold = number("above it a bit is 1 (drag the dashed line): half way between the two levels where empty", "threshold");
    const auto = button("Auto", () => { sps.value = offset.value = threshold.value = ""; look_at(p); });
    auto.title = "estimate all three again";
    const fail = text => { $("note").textContent = text; };
    const demod = button("Demodulate ▸", () => {
        if (!["amplitude", "frequency"].includes(p.sl.mode.value)) { fail("choose amplitude or frequency (differential is sliced as it is: Slice)"); return; }
        $("note").textContent = "";
        shell.send({type: "demodulate", layer: p.shown.layer, mode: p.sl.mode.value, sps: sps.value || p.shown.sps});
    });
    demod.title = "add the demodulator (AM or FM) as a step: the next layer is real, and can be sliced";
    const apply = button("Slice ▸", () => {
        const s = p.shown, step = Number(sps.value || s.sps);
        if (!s || s.offset === null) { fail("nothing to slice here: too few samples"); return; }
        const first = ((Number(offset.value || s.offset) % step) + step) % step;
        $("note").textContent = "";
        shell.send({type: "slice", layer: s.layer, sps: step, offset: first, threshold: Number(threshold.value || s.threshold), mode: p.sl.mode.value});
    });
    apply.title = "add steps that read these bits (Level, Recover timing with a fixed grid, Demap): they stay in the profile";
    head.append(auto, demod, apply);
    p.sl = {mode, sps, offset, threshold, demod, apply, layer: null, line: undefined, value_at: () => 0};
}

// what the slicer asks of the server: its settings, blank (to be estimated) for a layer it was not on
function slicer_ask(p, at) {
    const s = p.sl;
    if (!s) return undefined;
    if (s.layer !== at) {
        s.layer = at;
        s.sps.value = s.offset.value = s.threshold.value = "";
        s.mode.replaceChildren();
    }
    return {mode: s.mode.value, sps: s.sps.value, offset: s.offset.value, threshold: s.threshold.value};
}

// ---- the table: bits, hex and text side by side, rows compared with one, fields named

const LABEL_TYPES = ["address", "length", "counter", "checksum", "data", "constant", "id", "flags"];
const labelled = new Map(); // "file layer length" -> the fields named there: [{name, start, bits, type}]
const table_rows = p => Math.max(8, Math.min(TABLE_ROWS, Math.floor(settings_cells / p.width)));
const settings_cells = 24000; // bits drawn as cells at most

let checking = null; // the table asking whether bits picked are a check: {key, pane, a, b}
let suggesting = null; // the table asking for fields: {key, pane}
const fields_of = p => labelled.get(`${state.file} ${p.tbl?.layer} ${p.tbl?.length}`) ?? [];

function table_bar(p, head) {
    const only = el("input");
    only.type = "checkbox";
    only.addEventListener("change", () => { p.only = only.checked; again(p); });
    const only_label = el("label", "only what differs ");
    only_label.title = "show only the bit columns that differ from the reference row (click a row's number to make it the reference)";
    only_label.append(only);
    const name = el("input");
    name.placeholder = "field name";
    name.size = 10;
    const kind = el("select");
    kind.title = "what the field is";
    kind.append(...LABEL_TYPES.map(t => el("option", t)));
    const add = button("Name bits", () => {
        if (!p.picked) { $("note").textContent = "click the field's first bit, and shift-click its last"; return; }
        const [a, b] = [Math.min(p.picked.a, p.picked.b), Math.max(p.picked.a, p.picked.b)];
        const now = fields_of(p), mine = {name: name.value.trim(), start: a, bits: b - a + 1, type: kind.value};
        if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(mine.name)) { $("note").textContent = "a name: letters, digits and _"; return; }
        if (now.some(f => f.name === mine.name)) { $("note").textContent = `${mine.name} is a field already`; return; }
        if (now.some(f => f.start < a + mine.bits && a < f.start + f.bits)) { $("note").textContent = "those bits are in a field already"; return; }
        $("note").textContent = "";
        labelled.set(`${state.file} ${p.tbl.layer} ${p.tbl.length}`, [...now, mine].sort((x, y) => x.start - y.start));
        name.value = "";
        p.picked = null;
        again(p);
    });
    add.title = "name the bits picked (click the first, shift-click the last)";
    const apply = button("Read by names ▸", () => {
        const fields = fields_of(p);
        if (!fields.length || !p.tbl) { $("note").textContent = "name some bits first"; return; }
        $("note").textContent = "";
        shell.send({type: "label", layer: p.tbl.layer, fields, length: p.tbl.length});
        labelled.delete(`${state.file} ${p.tbl.layer} ${p.tbl.length}`);
    });
    apply.title = "add a step that reads every row by the names: a header, saved with the profile";
    const guess = button("Suggest fields", () => {
        if (!p.tbl) return;
        suggesting = {key: `${state.file} ${p.tbl.layer} ${p.tbl.length}`, pane: p};
        shell.send({type: "suggest", layer: p.tbl.layer, length: p.tbl.length});
    });
    const check = button("Is it a check?", () => {
        if (!p.tbl || !p.picked) { $("note").textContent = "pick the bits of the field first: click its first bit, shift-click its last"; return; }
        const [a, b] = [Math.min(p.picked.a, p.picked.b), Math.max(p.picked.a, p.picked.b)];
        checking = {key: `${state.file} ${p.tbl.layer} ${p.tbl.length}`, pane: p, a, b};
        shell.send({type: "check", layer: p.tbl.layer, start: a, bits: b - a + 1, length: p.tbl.length});
    });
    check.title = "try every CRC and checksum on the rows, with the bits picked as the check; if one explains them it is named a checksum";
    guess.title = "name the fields from what changes between the rows: constants, counters, ids, lengths, flags, a CRC or checksum, data";
    const wipe = button("Clear", () => { labelled.delete(`${state.file} ${p.tbl?.layer} ${p.tbl?.length}`); p.ref = null; p.picked = null; again(p); });
    wipe.title = "forget the names, the reference row and the bits picked";
    head.append(only_label, guess, check, name, kind, add, apply, wipe);
}

const again = p => { if (p.rows) table(p, p.box.children[1], p.rows.rows, p.rows.first, p.tbl); };

function table_of_messages(p, msg) {
    const rows = msg.items.map(m => {
        const hex = m.frame || m.payload || "", n = m.frame ? m.frame_bits : m.bits;
        const bytes = (hex.match(/../g) || []).map(h => parseInt(h, 16)), row = new Uint8Array(Math.min(n ?? bytes.length * 8, bytes.length * 8));
        for (let i = 0; i < row.length; i++) row[i] = (bytes[i >> 3] >> (7 - (i & 7))) & 1;
        return row;
    }).slice(0, table_rows(p));
    p.said = `${rows.length} messages` + (msg.items.length > rows.length ? ` of ${msg.items.length}` : "");
    table(p, p.box.children[1], rows, 0, {layer: msg.layer, length: rows[0]?.length ?? 0, messages: true});
}

const textual = b => b >= 32 && b < 127 ? String.fromCharCode(b) : "·";
const bits_value = (row, a, b) => {
    if (b >= row.length) return null;
    let v = 0n;
    for (let i = a; i <= b; i++) v = (v << 1n) | BigInt(row[i]);
    return v;
};

function table(p, body, rows, first, at = null) {
    p.rows = {rows, first};
    p.tbl = at ?? {layer: p.shown?.layer ?? layer_of(p), length: p.width};
    const width = Math.max(0, ...rows.map(r => r.length)), fields = fields_of(p), ref = p.ref === null ? null : rows[p.ref - first];
    // the columns that differ from the reference, in any row
    let columns = [...Array(width).keys()];
    if (ref && p.only) columns = columns.filter(c => rows.some(r => c < r.length && r[c] !== ref[c]));
    const table = el("table", undefined, "bytes");
    const cells = []; // per row: {bits: Map(c -> el), hex: [el], text: [el]}
    const field_at = c => fields.find(f => c >= f.start && c < f.start + f.bits);
    const head = el("tr");
    head.append(el("th", "#"));
    const names = el("th", undefined, "namesrow");
    head.append(names, el("th", "hex"), el("th", "text"));
    if (p.picked) head.append(el("th", "value"));
    if (fields.length) head.append(el("th", "fields"));
    table.append(head);
    const hot = {on: []};
    const span = p.tbl.messages ? null : traced?.spans[p.tbl.layer];
    rows.forEach((row, r) => {
        const tr = el("tr", undefined, p.ref === first + r ? "reference" : "");
        const number = el("td", String(first + r), "number");
        number.title = "click to compare the other rows with this one";
        number.addEventListener("click", () => { p.ref = p.ref === first + r ? null : first + r; again(p); });
        const bitcell = el("td", undefined, "bits"), hexcell = el("td", undefined, "hexes"), textcell = el("td", undefined, "texts");
        const mine = {bits: new Map(), hex: [], text: []};
        let last = -2;
        for (const c of columns) {
            if (c >= row.length) continue;
            const b = el("span", String(row[c]), "b");
            b.dataset.r = r;
            b.dataset.c = c;
            if (c % 8 === 0 && !p.only) b.classList.add("byte");
            const bit = (first + r) * p.width + c;
            if (span && bit >= span[0] && bit < span[1]) b.classList.add("sel");
            if (p.tbl.messages && traced?.message === first + r && traced.layer === p.tbl.layer) b.classList.add("sel");
            if (p.only && c !== last + 1) b.classList.add("gap");
            last = c;
            if (ref && row[c] !== ref[c]) b.classList.add("diff");
            const f = field_at(c);
            if (f) {
                b.classList.add("field", `type-${f.type}`);
                b.title = `${f.name} (${f.type})`;
            }
            mine.bits.set(c, b);
            bitcell.append(b);
        }
        if (!p.only) {
            for (let k = 0; k * 8 < row.length; k++) {
                let v = 0;
                for (let i = 0; i < 8; i++) v = (v << 1) | (row[k * 8 + i] ?? 0);
                const h = el("span", v.toString(16).padStart(2, "0"), "h"), t = el("span", textual(v), "t");
                h.dataset.r = t.dataset.r = r;
                h.dataset.k = t.dataset.k = k;
                mine.hex.push(h);
                mine.text.push(t);
                hexcell.append(h);
                textcell.append(t);
            }
        } else {
            hexcell.textContent = textcell.textContent = "";
        }
        tr.append(number, bitcell, hexcell, textcell);
        if (p.picked) {
            const [a, b] = [Math.min(p.picked.a, p.picked.b), Math.max(p.picked.a, p.picked.b)], v = bits_value(row, a, b);
            tr.append(el("td", v === null ? "" : `${v} (0x${v.toString(16)})`, "value"));
        }
        if (fields.length) { // what each named field says in this row, by its type
            const cell = el("td", undefined, "decoded");
            for (const f of fields) {
                const v = bits_value(row, f.start, f.start + f.bits - 1);
                if (v === null) continue;
                const text = ["counter", "length", "id", "flags", "address"].includes(f.type) ? `${v}` : `0x${v.toString(16).padStart(Math.ceil(f.bits / 4), "0")}`;
                cell.append(el("span", `${f.name}=${text}`, `got type-${f.type}`));
            }
            tr.append(cell);
        }
        cells.push(mine);
        table.append(tr);
    });
    // the names of the fields, over the first row
    for (const f of fields) {
        const chip = el("span", `${f.name} · ${f.type} · ${f.start}${f.bits > 1 ? `–${f.start + f.bits - 1}` : ""}`, `chip type-${f.type}`);
        names.append(chip);
    }
    if (!fields.length) names.textContent = "";
    const paint = () => { // the bits picked
        for (const row of cells) for (const b of row.bits.values()) b.classList.remove("picked");
        if (!p.picked) return;
        const [a, b] = [Math.min(p.picked.a, p.picked.b), Math.max(p.picked.a, p.picked.b)];
        for (const row of cells) for (let c = a; c <= b; c++) row.bits.get(c)?.classList.add("picked");
    };
    table.addEventListener("click", e => {
        const c = e.target.dataset?.c;
        if (c === undefined) return;
        const at = Number(c);
        p.picked = e.shiftKey && p.picked ? {a: p.picked.a, b: at} : {a: at, b: at};
        again(p); // (the value column follows)
        const row = first + Number(e.target.dataset.r);
        if (p.tbl.messages) pick_span(p, p.tbl.layer, 0, 1, row);
        else pick_span(p, p.tbl.layer, row * p.width + Math.min(p.picked.a, p.picked.b), row * p.width + Math.max(p.picked.a, p.picked.b) + 1);
    });
    // a byte under the pointer lights in the three columns
    table.addEventListener("pointerover", e => {
        for (const x of hot.on) x.classList.remove("hot");
        hot.on = [];
        const t = e.target, r = t.dataset?.r;
        if (r === undefined) return;
        const k = t.dataset.k !== undefined ? Number(t.dataset.k) : Math.floor(Number(t.dataset.c) / 8), mine = cells[Number(r)];
        for (let c = k * 8; c < k * 8 + 8; c++) if (mine.bits.has(c)) hot.on.push(mine.bits.get(c));
        if (mine.hex[k]) hot.on.push(mine.hex[k], mine.text[k]);
        for (const x of hot.on) x.classList.add("hot");
    });
    const top = body.scrollTop;
    body.replaceChildren(table);
    body.scrollTop = top;
    paint();
    let said = p.said ?? "";
    if (p.picked) {
        const a = Math.min(p.picked.a, p.picked.b), b = Math.max(p.picked.a, p.picked.b);
        said += ` · bits ${a}${b > a ? `–${b}` : ""} picked (${b - a + 1})`;
    }
    if (ref) said += ` · compared with row ${p.ref}`;
    p.box.querySelector(".where").textContent = said;
}

const PLOTS = {
    spectrum(p, g, w, h, buffer, color) {
        const db = new Float32Array(buffer);
        // a column of pixels shows the strongest bin that falls in it: a narrow signal is not lost
        const cols = Math.min(w, db.length), top = new Float32Array(cols).fill(-Infinity);
        for (let i = 0; i < db.length; i++) {
            const c = Math.floor(i * cols / db.length);
            top[c] = Math.max(top[c], db[i]);
        }
        const hi = top.reduce((a, b) => Math.max(a, b)) + 5, lo = db.reduce((a, b) => Math.min(a, b)) - 2;
        const y = v => (h - 16) * (hi - v) / (hi - lo);
        g.strokeStyle = color("border-muted");
        g.fillStyle = color("text-muted");
        for (let v = Math.ceil(lo / 10) * 10; v < hi; v += 10) {
            line(g, 2, i => i * w, () => y(v));
            g.fillText(`${v} dB`, 4, y(v) - 2);
        }
        for (let k = 0; k <= 4; k++) {
            const x = k * w / 4, text = across(p, k / 4);
            line(g, 2, () => x, i => i * (h - 16));
            g.fillText(text, Math.max(0, Math.min(w - g.measureText(text).width, x - g.measureText(text).width / 2)), h - 3);
        }
        g.strokeStyle = color("info");
        line(g, cols, i => i * w / cols, i => y(top[i]));
    },
    waterfall(p, g, w, h, buffer) {
        const {rows, bins} = p.shown;
        plotting.image(g, new Uint8Array(buffer), bins, rows, w, h);
        p.box.querySelector(".where").textContent = `${across(p, 0)} to ${across(p, 1)}, time downward`;
    },
    // the whole file, however long, with the part being looked at marked
    file(p, g, w, h, buffer, color) {
        PLOTS.waterfall(p, g, w, h, buffer);
        const [a, b] = p.shown.taken;
        if (b - a < 0.999) {
            g.strokeStyle = color("success");
            g.lineWidth = 2;
            g.strokeRect(1, a * h, w - 2, Math.max(2, (b - a) * h));
            g.lineWidth = 1;
        }
        p.box.querySelector(".where").textContent += `, ${Number((state.total / p.shown.Fs).toPrecision(4))} s in all`;
    },
    slicer(p, g, w, h, buffer, color) {
        const {count, bits: n, offset, sps, threshold, opening, modes, mode, start} = p.shown, s = p.sl;
        const y = new Float32Array(buffer, 0, count), bits = new Uint8Array(buffer, count * 4, n ?? 0);
        if (s.mode.options.length !== modes.length) s.mode.replaceChildren(...modes.map(m => el("option", m)));
        s.mode.value = mode;
        const complex = modes.length > 1;
        s.demod.hidden = !complex;
        s.apply.hidden = complex;
        s.sps.placeholder = Number(sps.toPrecision(5));
        if (offset !== null) {
            if (!s.sps.value) s.sps.value = String(Number(sps.toPrecision(6)));
            if (!s.offset.value) s.offset.value = String(Number(offset.toPrecision(6)));
            if (!s.threshold.value) s.threshold.value = String(Number(threshold.toPrecision(4)));
        }
        let lo = Infinity, hi = -Infinity;
        for (const v of y) { if (v < lo) lo = v; if (v > hi) hi = v; }
        if (threshold !== null) { lo = Math.min(lo, threshold); hi = Math.max(hi, threshold); }
        const pad = (hi - lo) * 0.08 || 1, top = 16, low = 12;
        lo -= pad;
        hi += pad;
        const at = v => top + (h - top - low) * (hi - v) / (hi - lo), x = i => i * w / Math.max(1, count - 1);
        // the bits: a tick where each is decided, its digit above when there is room
        if (offset !== null) {
            const room = sps * w / Math.max(1, count - 1);
            g.strokeStyle = color("border-muted");
            g.fillStyle = color("text");
            g.textAlign = "center";
            g.font = "12px monospace";
            for (let k = 0; k < n; k++) {
                const px = x(offset - start + k * sps);
                line(g, 2, i => px, i => i ? h - low : top);
                if (room >= 9) g.fillText(String(bits[k]), px, 12);
            }
            g.textAlign = "left";
            g.font = "11px monospace";
        }
        g.strokeStyle = color("info");
        line(g, count, i => x(i), i => at(y[i]));
        if (threshold !== null) {
            g.strokeStyle = color("warning");
            g.setLineDash([5, 4]);
            line(g, 2, i => i * w, () => at(threshold));
            g.setLineDash([]);
            s.line = at(threshold);
            s.value_at = py => hi - (py - top) / (h - top - low) * (hi - lo);
        } else {
            s.line = undefined;
        }
        g.fillStyle = color("text-muted");
        const read = {real: "as it is", amplitude: "amplitude", frequency: "frequency (Hz)", phase: "phase (rad)", differential: "cos of the phase change a bit"}[mode];
        g.fillText(`${read}${n !== undefined && offset !== null ? `  ${n} bits, eye ${Math.round(100 * Math.max(0, opening))}% open` : ""}`, 4, h - 2);
    },
    iq(p, g, w, h, buffer, color) {
        const v = new Float32Array(buffer), step = p.shown.complex ? 2 : 1, n = v.length / step, top = reach(v);
        const y = a => h / 2 * (1 - a / top);
        g.strokeStyle = color("border");
        line(g, 2, i => i * w, () => h / 2);
        for (let k = 0; k < step; k++) {
            g.strokeStyle = color(k ? "warning" : "info");
            line(g, n, i => i * w / Math.max(1, n - 1), i => y(v[step * i + k]));
        }
        g.fillStyle = color("text-muted");
        g.fillText(`±${Number(top.toPrecision(3))}${p.shown.complex ? "  I blue, Q yellow" : ""}`, 4, 12);
    },
    constellation(p, g, w, h, buffer, color, turn) {
        const v = new Float32Array(buffer), cplx = p.shown.complex, step = cplx ? 2 : 1, labels = p.shown.labels ?? [];
        const top = Math.max(reach(v), ...labels.map(([i, q]) => 1.2 * Math.max(Math.abs(i), Math.abs(q))));
        const size = Math.min(w, h), left = (w - size) / 2, upper = (h - size) / 2;
        const at = a => size / 2 * (1 + a / top);
        g.strokeStyle = color("border-muted");
        line(g, 2, i => left + i * size, () => h / 2);
        line(g, 2, () => w / 2, i => upper + i * size);
        g.fillStyle = color("info");
        g.globalAlpha = v.length / step > 2000 ? 0.35 : 0.8;
        const cos = Math.cos(turn * Math.PI / 180), sin = Math.sin(turn * Math.PI / 180);
        for (let i = 0; i < v.length; i += step) {
            // (levels alone: along the axis, spread a little so their crowding shows)
            const re = v[i], im = cplx ? v[i + 1] : ((i % 41) / 40 - 0.5) * top / 4;
            g.fillRect(left + at(re * cos - im * sin) - 1, upper + size - at(re * sin + im * cos) - 1, 2, 2);
        }
        g.globalAlpha = 1;
        const span = selected(p);
        if (span) {
            g.fillStyle = color("success");
            for (let i = Math.max(0, span[0] - p.shown.start) * step; i < Math.min(v.length, (span[1] - p.shown.start) * step); i += step) {
                const re = v[i], im = cplx ? v[i + 1] : ((i % 41) / 40 - 0.5) * top / 4;
                g.fillRect(left + at(re * cos - im * sin) - 2, upper + size - at(re * sin + im * cos) - 2, 4, 4);
            }
        }
        // the points and their bits stay put: it is the symbols that turn over them
        g.font = `${labels.length > 64 ? 9 : labels.length > 16 ? 11 : 15}px monospace`;
        g.textAlign = "center";
        g.lineWidth = 3;
        g.strokeStyle = color("bg-dark");
        for (const [i, q, bits] of labels) {
            const x = left + at(i), y = upper + size - at(q);
            g.fillStyle = color("warning");
            g.fillRect(x - 3, y, 7, 1);
            g.fillRect(x, y - 3, 1, 7);
            g.fillStyle = color("text");
            g.strokeText(bits, x, y - 7);
            g.fillText(bits, x, y - 7);
        }
        g.textAlign = "left";
        g.lineWidth = 1;
        g.font = "11px monospace";
        g.fillStyle = color("text-muted");
        g.fillText(`±${Number(top.toPrecision(3))}${labels.length ? `  bits of ${p.shown.mod}` : ""}`, 4, 12);
    },
};

// the payload as text where it all is, else its hex
function readable(hex) {
    const bytes = (hex.match(/../g) || []).map(h => parseInt(h, 16));
    return bytes.length && bytes.every(b => b >= 32 && b < 127) ? String.fromCharCode(...bytes) : hex;
}

function items(p, msg) {
    p.msgs = msg;
    if (p.type === "table") { table_of_messages(p, msg); return; }
    if (p.type === "messages") listed_in(p);
}

function messages_bar(p, head) {
    const words = el("input");
    words.type = "search";
    words.placeholder = "filter";
    words.title = "only those holding every word typed";
    words.value = p.words ?? "";
    words.addEventListener("input", () => { p.words = words.value; if (p.msgs) listed_in(p); });
    const failed = el("input"), label = el("label", "failed only ");
    failed.type = "checkbox";
    failed.checked = !!p.failed;
    failed.addEventListener("change", () => { p.failed = failed.checked; if (p.msgs) listed_in(p); });
    label.append(failed);
    head.append(words, label);
}

// a message in a line: whether its check passed, when, what it is, a field or two (else its data)
function row_of(m, i) {
    const mark = m.crc_ok === true ? "✓" : m.crc_ok === false ? "✗" : "·";
    const when = typeof m.time === "number" ? `${m.time.toFixed(4)} s` : typeof m.sample === "number" ? `sample ${m.sample.toLocaleString()}` : "";
    const fields = Object.entries(m.fields ?? {}).filter(([, v]) => ["string", "number", "boolean"].includes(typeof v) && String(v).length <= 16)
        .slice(0, 3).map(([k, v]) => `${k} ${v}`).join(", ");
    return [`${i + 1}`.padStart(3), mark, m.kind, when, fields || (m.payload ? readable(m.payload) : "")].filter(Boolean).join("  ");
}

function listed_in(p) {
    const msg = p.msgs, body = p.box.children[1], all = state.layers[msg.layer]?.messages ?? 0;
    const words = loose(p.words ?? "").split(" ").filter(Boolean);
    const open = new Set([...body.querySelectorAll("details[open]")].map(e => e.dataset.i));
    const span = traced?.spans[0]; // (a message says the input's sample it starts at)
    const starts = msg.items.map(m => m.sample).filter(s => typeof s === "number");
    const top = body.scrollTop, shown = [];
    let marked = null;
    msg.items.forEach((m, i) => {
        if (p.failed && m.crc_ok !== false) return;
        const text = `${m.kind}  ${m.payload ? readable(m.payload) : JSON.stringify(m.fields)}`;
        if (words.length && !words.every(w => loose(`${text} ${JSON.stringify(m.fields)}`).includes(w))) return;
        const entry = el("details", undefined, m.crc_ok === false ? "bad" : "");
        entry.dataset.i = i;
        entry.open = open.has(String(i));
        const chosen = traced?.message === i && traced.layer === msg.layer;
        // (the one the selection starts in, and those it reaches)
        const covered = span && typeof m.sample === "number" && m.sample < span[1] &&
            (m.sample >= span[0] || !starts.some(s => s > m.sample && s <= span[0]));
        if (chosen || covered) { entry.classList.add("sel"); marked ??= entry; }
        const head = el("summary", row_of(m, i));
        head.title = text;
        head.addEventListener("click", e => {
            e.preventDefault(); // (opened here: choosing it lists them again, before the browser would have)
            entry.open = !entry.open;
            pick_span(p, msg.layer, 0, 1, i);
        });
        entry.append(head, ...(frames.has(m) ? [frames.opener(m, state.profile ?? undefined)] : []), el("pre", JSON.stringify(m, null, 2)));
        shown.push(entry);
    });
    p.box.querySelector(".where").textContent = (all > msg.items.length ? `the first ${msg.items.length} of ${all} messages` : `${msg.items.length} messages`) +
        (shown.length < msg.items.length ? `, ${shown.length} shown` : "");
    body.replaceChildren(...shown);
    body.scrollTop = top;
    if (marked && traced.pane !== p) marked.scrollIntoView({block: "nearest"});
}

// ---- what is under the pointer, in words

function pointed(p, e) {
    const s = p.shown;
    if (p.type === "raster") {
        const at = cell_at(p, e);
        return at ? `bit ${at[0]}, column ${at[1]}` : null;
    }
    const canvas = p.box.children[1].querySelector("canvas");
    if (!canvas || !s?.buffer || !s.count) return null;
    const r = canvas.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
    if (x < 0 || x > 1 || y < 0 || y > 1) return null;
    if (p.type === "spectrum") {
        const db = new Float32Array(s.buffer);
        return `${across(p, x)}  ${db[Math.min(db.length - 1, Math.floor(x * db.length))].toFixed(1)} dB`;
    }
    if (p.type === "waterfall" || p.type === "file") {
        const level = new Uint8Array(s.buffer)[Math.min(s.rows - 1, Math.floor(y * s.rows)) * s.bins + Math.min(s.bins - 1, Math.floor(x * s.bins))];
        return `${across(p, x)}  ${duration(seconds_at(p, y))}  ${(s.lo + level / 255 * (s.hi - s.lo)).toFixed(1)} dB`;
    }
    if (p.type === "iq" || p.type === "slicer") {
        const i = Math.round(x * (s.count - 1)), at = s.start + i, v = new Float32Array(s.buffer, 0, s.count * (s.complex ? 2 : 1));
        const value = s.complex ? `I ${v[2 * i].toPrecision(3)}, Q ${v[2 * i + 1].toPrecision(3)}` : v[i].toPrecision(4);
        return `${p.rep.replace(/s$/, "")} ${at}${s.Fs ? `  ${duration(at / s.Fs)}` : ""}  ${value}`;
    }
    return null;
}

$("selection").querySelector("button").addEventListener("click", unselect);
document.addEventListener("keydown", e => {
    if (e.key === "Escape" && here() && !e.target.closest("input, select, textarea")) unselect();
});
$("profile-download").addEventListener("click", () => shell.download("profile", {name: $("name").value.trim() || "downloaded/chain"}));
const WAYS = {
    file: () => { shell.choose("file"); $("open").click(); },
    capture: () => { shell.choose("capture"); $("captures").focus(); },
    generator: () => shell.go("generator"),
    profiles: () => shell.go("profiles"),
};
$("wb-empty").addEventListener("click", e => WAYS[e.target.closest("[data-way]")?.dataset.way]?.());
$("profile-about").addEventListener("click", () => { if ($("profile").value.trim()) shell.part("profiles").about($("profile").value.trim()); });
$("from").addEventListener("submit", e => {
    e.preventDefault();
    $("note").textContent = "";
    editing = null;
    pending = "profile";
    shell.send({type: "profile", name: $("profile").value});
});
const history_ = kind => { $("note").textContent = ""; editing = null; shell.send({type: kind}); };
$("undo").addEventListener("click", () => history_("undo"));
$("redo").addEventListener("click", () => history_("redo"));
document.addEventListener("keydown", e => {
    // (in a field, Ctrl+Z is its own)
    if (!(e.ctrlKey || e.metaKey) || e.target.closest("input, select, textarea") || $("view-workbench").hidden) return;
    const key = e.key.toLowerCase();
    if (key !== "z" && key !== "y") return;
    e.preventDefault();
    history_(key === "y" || e.shiftKey ? "redo" : "undo");
});
$("next").addEventListener("click", () => { adding = !adding; adder(); if (adding) $("filter").focus(); });
$("build").addEventListener("click", () => {
    $("note").textContent = "";
    searched = true;
    shell.send({type: "build", mod: last().rep === "symbols" && !$("mod").hidden ? $("mod").value : null});
});
$("filter").addEventListener("input", picker);
$("stop").addEventListener("click", () => {
    $("stop").disabled = true;
    $("stop").textContent = "stopping…";
    shell.send({type: "stop"});
});
$("search").addEventListener("click", () => { $("note").textContent = ""; shell.send({type: "search", mod: $("mod").value}); });
$("name").addEventListener("input", () => $("saved").replaceChildren());
$("save").addEventListener("submit", e => {
    e.preventDefault();
    $("note").textContent = "";
    shell.send({type: "save", name: $("name").value});
});
$("start").addEventListener("change", () => { for (const p of panes) p.tfrom = 0; look(); if ($("surveying").checked) survey(); });
$("survey").addEventListener("click", () => {
    $("note").textContent = "";
    if (!survey()) $("note").textContent = "a survey needs a spectrum or waterfall of samples shown";
});
$("surveying").addEventListener("change", () => {
    if ($("surveying").checked) survey();
});
$("marked-clear").addEventListener("click", () => {
    kept.clear();
    $("surveying").checked = false;
    $("surveyed").textContent = "";
    list_boxes();
});
if (asked_of.query.survey) $("surveying").checked = true;
$("restore-go").addEventListener("click", restore);
document.addEventListener("captures", () => { offered(); shell.save(); });
$("restore-no").addEventListener("click", () => { offer = null; queue = []; restoring = false; offered(); });
$("kept").addEventListener("submit", e => {
    e.preventDefault();
    $("note").textContent = "";
    shell.send({type: "open", name: $("captures").value});
});

$("add-pane").addEventListener("click", () => {
    const p = pane();
    docked.add(p);
    panes.push(p);
    boxed_up(p);
    docked.render();
    keep();
    if (state) look_at(p);
});
$("arrange").addEventListener("click", () => {
    side_by_side = !side_by_side;
    docked.restore(null, side_by_side);
    keep();
    build();
});

build();
shell.view("workbench", {
    handle,
    binary,
    link,
    reopen() { offer ??= held(); }, // (a server begun again has none of it: offered once it has said what it has)
    lost() {
        busy(null);
        asked.clear();
        awaiting = null;
        for (const p of panes) p.waiting = 0;
    },
    shown() { if (state) { chain(); header(); look(); } },
    opened: () => !!state?.layers.length,
});

$("origin-back").addEventListener("click", () => $("tabs").querySelector('[data-tab="monitor"]').click());

// a signal set up by hand: a continuous one is a box of the first layer; a system of bursts is told to the server, which lists it
// with those found (and demodulates them as any)
{
    const kind = () => document.querySelector("input[name=hand-kind]:checked").value;
    const unit_for = hz => hz >= 2e6 ? ["MHz", 1e6] : hz < 2e3 ? ["Hz", 1] : ["kHz", 1e3]; // (the unit that reads well for a width)
    const field = id => { const v = $(id).value.trim(); return v === "" ? null : Number(v); };
    const show = () => {
        const bursts = kind() === "bursts";
        $("hand-continuous").hidden = bursts;
        $("hand-bursts").hidden = !bursts;
        $("hand-center-unit").textContent = state?.cf ? "MHz" : "kHz from the center";
        $("hand-help").textContent = bursts
            ? "Channels, their width and when each burst comes: the system is listed with the bursts found, to plan and demodulate."
            : "A box on the signal, as if drawn: cut it out, and search it for what is in it.";
        $("hand-said").textContent = "";
    };
    document.querySelectorAll("input[name=hand-kind]").forEach(r => r.addEventListener("change", show));
    // the boxes of the file's own samples, to read a system off
    const hand_boxes = () => listed().filter(({set}) => set.layer === 0);
    $("hand-open").addEventListener("click", () => {
        if (!state?.layers?.length) { $("note").textContent = "open a file first"; return; }
        $("hand-box").replaceChildren(new Option("none: use the center and width"), ...hand_boxes().map((entry, i) => new Option(`${i + 1} · ${told(entry)}`, String(i))));
        show();
        $("hand").showModal();
    });
    $("hand-find").addEventListener("click", () => {
        const at = $("hand-box").value, boxes = hand_boxes();
        let low, high, first = null, last = null;
        if (at !== "") {
            ({low, high} = boxes[Number(at)].box);
            [first, last] = boxes[Number(at)].box.time ?? [null, null];
        } else if (field("hand-center") !== null && field("hand-width") !== null) { // (the channels, from the first on)
            const unit = Number($("hand-unit").value), wide = kind() === "bursts" ? Math.max(0, (field("hand-count") ?? 1) - 1) * (field("hand-spacing") ?? 0) * unit : 0;
            const middle = hertz("hand-center") - (state.cf ?? 0);
            low = middle - field("hand-width") * unit / 2; high = middle + wide + field("hand-width") * unit / 2;
        } else { $("hand-said").textContent = "choose a box, or give a center and width to look round"; return; }
        if (kind() === "bursts") {
            $("hand-said").textContent = "";
            shell.send({type: "bursts_measure", low, high, first, last});
            return;
        }
        // a continuous signal: the survey's, the one that most of the box is on
        if (asked.has(0)) { $("hand-said").textContent = "a survey is running: try again in a moment"; return; }
        $("hand-said").textContent = "looking…";
        hand_read = found => {
            const over = b => Math.min(high, b.high) - Math.max(low, b.low);
            const best = found.filter(b => over(b) > 0 && (first === null || !b.time || (b.time[1] >= first && b.time[0] <= last)))
                .sort((x, y) => over(y) / (y.high - y.low) - over(x) / (x.high - x.low) || over(y) - over(x))[0];
            if (!best) { $("hand-said").textContent = "no signal was found in the box: draw it round the signal, or widen it"; return; }
            $("hand-center").value = Number((((best.low + best.high) / 2 + (state.cf ?? 0)) / (state.cf ? 1e6 : 1e3)).toPrecision(9));
            { const [name, by] = unit_for(best.high - best.low); $("hand-unit").value = by; $("hand-width").value = Number(((best.high - best.low) / by).toPrecision(4)); }
            $("hand-from").value = best.time ? Number(best.time[0].toPrecision(6)) : "";
            $("hand-to").value = best.time ? Number(best.time[1].toPrecision(6)) : "";
            $("hand-said").textContent = `found a signal${best.snr == null ? "" : ` of ${best.snr.toFixed(0)} dB`}${best.baud ? ` at ${hz(best.baud, "Bd")}` : ""}. Change what is not right, then Add.`;
        };
        asked.set(0, {start: first_shown(), ...looked()});
        shell.send({type: "survey", layer: 0, start: first_shown()});
    });
    $("hand-cancel").addEventListener("click", () => $("hand").close());
    const hertz = id => field(id) * (state?.cf ? 1e6 : 1e3); // [Hz] (absolute, with a center; else from it)
    $("hand-form").addEventListener("submit", e => {
        e.preventDefault();
        const unit = Number($("hand-unit").value), width = field("hand-width") * unit;
        if (kind() === "continuous") {
            const middle = hertz("hand-center") - (state.cf ?? 0), from = field("hand-from"), to = field("hand-to");
            const time = from === null && to === null ? null : [from ?? 0, to ?? state.layers[0].count / state.layers[0].Fs];
            boxes_of(0).items.push({low: middle - width / 2, high: middle + width / 2, time, drawn: true});
            list_boxes();
            $("hand").close();
            return;
        }
        shell.send({type: "bursts_add", center: hertz("hand-center"), width, count: field("hand-count") ?? 1, spacing: (field("hand-spacing") ?? 0) * unit,
                    length: (field("hand-length") ?? 0) / 1e3, period: (field("hand-period") ?? 0) / 1e3, start: (field("hand-start") ?? 0) / 1e3,
                    hops: $("hand-hops").checked});
        $("hand").close();
    });
}
}
