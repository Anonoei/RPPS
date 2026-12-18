"use strict";
// The monitor view: a monitor's folder, and the runs that make them. What is shown (names, fields, payloads) came off the air: it goes in as text,
// never as HTML
{

const ROWS = 300;      // rows drawn in the table
const MESSAGES = 300;  // messages kept on the page
const ROWS_HELD = 600; // rows of the spectrum
const TICKS = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600, 7200]; // seconds between the map's times
const SLOW = 500;      // ms between the table's redraws while a run goes: the spectrum is drawn as it comes
const SPAN = [20, 45]; // dB the waterfall's colors span, at least and at most (stronger is all one color)
const signals = new Map(); // id -> signal
const spans = new Map();   // n -> span of presence
const heard = new Map();   // id -> its messages as last had: shown at once when it is chosen again
let rows = [];             // the spectrum's, oldest first: {time, mean, peak} (dB, from -Fs/2 up)
const image = document.createElement("canvas"); // their waterfall, a pixel a bin and row, the newest at the bottom
let drawn = null;          // what it was colored with {floor, span}; null: to be made
let fresh = 0;             // rows not yet in it
let held = null;           // {max, min} of the spectrum since each was last begun
const dropped = new Set(); // ids of signals gone whose held boxes were cleared
let band = [0, 1];         // the share of the band the spectrum and map show
const lines = new Map();   // id -> its row of the table
const NOTHING = {folder: "", Fs: null, cf: 0, time: 0, ended: false, written: null};
let monitor = NOTHING;
let chosen = null, pending = false, slow = null, listed = 0, detailed = ""; // detailed: what the detail shows, drawn again only when it changes
let runs = []; // the runs of the work folder
const QUIET = 8; // seconds without a sample more before a run going is said to have stopped giving them
let going = null, said_last = "", failed = false, since = 0, time_was = 0; // the run going, and when it last got on
let run_paused = false, settings = null, restarting = false, last_code = null; // settings: what the run going was started with
let recording = null; // the radio being recorded
let any_file = false; // a file is open: samples to monitor, or symbols or bits to search
let listed_once = false, captures = [], run_file = null, labels = {}, begun = {}, summaries = {}, unread = []; // labels, begun, summaries: of each run
let picked = null, shown_run = null; // the run clicked in the list (null: the one loaded), and the one that was loaded
// what the address (or a server come back) asks to be shown again, until it is
const asked = shell.opened.query.view === "monitor" ? shell.opened.query : {};
let wantRun = asked.run ?? null, wantSignal = asked.signal === undefined ? null : Number(asked.signal);
let wantRecording = asked.recording ?? null;

// the folder as it is (state: all of it, anew) and what came since (update)
function folder(msg) {
    if (msg.type === "state") {
        signals.clear();
        spans.clear();
        rows = [];
        drawn = held = null;
        dropped.clear();
        if (monitor.folder !== msg.monitor?.folder) { chosen = null; band = [0, 1]; heard.clear(); lines.clear(); $("signals").replaceChildren(); unchosen(); }
    }
    monitor = msg.monitor ?? NOTHING;
    for (const s of msg.signals) signals.set(s.id, s);
    for (const s of msg.spans) spans.set(s.n, s);
    if (msg.spectrum?.length) {
        const came = msg.spectrum.map(powers);
        rows = [...rows, ...came].slice(-ROWS_HELD);
        fresh += came.length;
        came.forEach(hold);
    }
    if (monitor.folder === wantRun) wantRun = null;
    if (monitor.time !== time_was) { time_was = monitor.time; since = performance.now(); }
    status();
    health();
    radio();
    list_runs();
    again();
    redraw(msg.type === "state");
}

// the signal asked for, once its run is shown and has it
function again() {
    if (wantRun === null && wantSignal !== null && signals.has(wantSignal)) {
        const id = wantSignal;
        wantSignal = null;
        choose(id);
    }
}

// a row of the spectrum as sent (rpps.analysis.monitor.spectrum) -> its powers [dB]
function powers({time, lo, hi, mean, peak}) {
    const dB = text => Float32Array.from(atob(text), c => lo + c.charCodeAt(0) * (hi - lo) / 255);
    return {time, mean: dB(mean), peak: dB(peak), top: hi};
}

function hold({mean, peak}) {
    if (held?.max.length !== peak.length) { held = {max: peak.slice(), min: mean.slice()}; return; }
    for (let i = 0; i < peak.length; i++) {
        held.max[i] = Math.max(held.max[i], peak[i]);
        held.min[i] = Math.min(held.min[i], mean[i]);
    }
}

function unchosen() {
    detailed = "";
    $("detail").className = "muted";
    $("detail").textContent = "Choose a signal on the map or in the table (rows take Tab and Enter) to see what the Monitor made of it.";
    $("message-bar").hidden = true;
    $("messages").replaceChildren();
}

const options = (select, names, first) => {
    const was = select.value;
    select.replaceChildren(...[...first === undefined ? [] : [["", first]], ...names.map(n => [n, n])].map(([value, text]) => {
        const o = document.createElement("option");
        o.value = value;
        o.textContent = text;
        return o;
    }));
    if (names.includes(was)) select.value = was;
};

const hz = v => v >= 1e6 ? `${+(v / 1e6).toFixed(6)}M` : v >= 1e3 ? `${+(v / 1e3).toFixed(3)}k` : `${v}`;
function parse_hz(text) {
    const found = /^\s*([0-9.]+)\s*([kMG]?)/.exec(text);
    return found ? Number(found[1]) * ({k: 1e3, M: 1e6, G: 1e9}[found[2]] ?? 1) : NaN;
}

// the recordings and runs there are, and the run going
function work(msg) {
    options($("captures"), msg.captures);
    document.dispatchEvent(new Event("captures")); // (the workbench's too: what it offers back may be one)
    recording = msg.recording ?? null;
    $("record").disabled = !!recording;
    $("record").textContent = recording ? "Recording…" : "Record";
    $("no-captures").hidden = !!msg.captures.length;
    $("open-capture").disabled = $("take-capture").disabled = $("capture-download").disabled = !msg.captures.length;
    captures = msg.captures;
    runs = msg.runs;
    unread = msg.unread ?? [];
    if (!listed_once) { listed_once = true; $("sec-runs").open = runs.length > 0 || unread.length > 0; } // (nothing under Runs: the first run starts from the empty state)
    run_file = msg.file;
    labels = msg.labels ?? {};
    begun = msg.started ?? {};
    summaries = msg.summaries ?? {};
    const opened = msg.opened;
    any_file = !!opened;
    shell.folders(msg.roots ?? []);
    $("run-file").textContent = opened?.name ?? "none chosen";
    $("file-rate").hidden = !opened?.fs;
    if (opened?.fs && document.activeElement !== $("file-fs")) $("file-fs").value = hz(opened.fs);
    $("file-does").textContent = !opened ? "" : opened.kind === "samples" ? "Start monitors its signals."
        : `Start searches its ${opened.kind} for codes and frames, in the Workbench.`;
    if (msg.running !== going) {
        const was = going;
        going = msg.running;
        since = performance.now();
        // (a radio going is set by its own controls: the source folds away, and comes back when the run ends)
        if (!going !== !was) $("sec-source").open = !going;
        if (!going) settings = null;
    }
    run_paused = msg.paused;
    last_code = msg.code;
    said_last = msg.log.at(-1) ?? "";
    failed = !msg.running && ![null, 0, 130, -2, -15].includes(msg.code);
    if (msg.settings) started(msg.settings);
    if (going) wantRun = null; // (the run going is the one shown: an earlier one asked for would put it away)
    if (wantRecording !== null && msg.captures.includes(wantRecording)) {
        $("captures").value = wantRecording;
        wantRecording = null;
    }
    if (wantRun !== null && monitor.folder !== wantRun) {
        if (runs.includes(wantRun)) shell.send({type: "run", name: wantRun});
        else { $("note").textContent = `no run ${wantRun} here`; wantRun = wantSignal = null; }
    } else wantRun = null;
    const said = msg.log.length > 0;
    $("log").hidden = !said;
    if (said) $("log").querySelector("pre").textContent = msg.log.join("\n");
    status();
    radio();
    list_runs();
    header();
    if (restarting && !going) {
        restarting = false;
        start();
    }
}

// the settings of the run going into the form: all of them when it is first heard of, then those changed since (by a
// control of the radio, or another browser), so that what is typed here and not yet taken up stays
function started(now) {
    const changed = settings === null ? now : Object.fromEntries(Object.entries(now).filter(([k, v]) => settings[k] !== v));
    settings = now;
    if (Object.keys(changed).length) fill(changed, now.from);
}

function fill(changed, from) {
    if (changed.from) shell.choose(changed.from);
    if (changed.blind !== undefined) $("blind").checked = changed.blind;
    if (changed.name !== undefined && captures.includes(changed.name)) $("captures").value = changed.name;
    if (from === "stream") tuned.set(changed);
}

// the form as a "start" says it
function form() {
    const of = shell.kind();
    const what = {stream: tuned, capture: () => ({name: $("captures").value}), file: () => ({})}[of]();
    return {from: of, blind: $("blind").checked, ...what};
}

// the settings in the form that are not those of the run going, in words
const NAMES = {from: "the source", name: "the recording", via: "the type", device: "the radio", servers: "the server", host: "the address",
               port: "the port", fmt: "the sample format", cf: "the frequency", fs: "the sample rate", lo: "DC leakage",
               gain: "the gain", blind: "blind"};
function changes() {
    if (!going || !settings) return [];
    const now = form();
    return Object.keys(NAMES).filter(k => k in now && (k in settings || now[k]) && String(now[k] ?? "") !== String(settings[k] ?? ""));
}

// a gain changed in the form is the radio's at once, where the run going is on a radio
function retune() {
    const now = form();
    if (going && settings?.from === "stream" && now.from === "stream" && now.via === "radio" && now.gain && now.gain !== settings.gain)
        shell.send({type: "tune", key: "gain", value: now.gain});
}

// why Start would be refused (empty: it would not)
function blocked() {
    if (shell.kind() === "file" && !any_file) return "Choose a file under Source, or choose a Stream.";
    if (shell.kind() === "capture" && !captures.length) return "No recording yet: choose a Stream to record one.";
    return "";
}

// a run's name as its time and what it is of
function named(name) {
    const found = /^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)-(.*)$/.exec(name);
    if (!found) return {what: name, when: ""};
    const [, year, month, day, hour, minute, second, what] = found;
    const today = new Date().toDateString() === new Date(year, month - 1, day).toDateString();
    return {what, when: `${today ? "" : `${month}-${day} `}${hour}:${minute}:${second}`};
}

// how long a run read and what it found, in words
function lasted({seconds, signals}) {
    const long = seconds === undefined ? "" : seconds < 1 ? `${Math.round(seconds * 1e3)} ms` : seconds < 60 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`;
    return [long, signals === undefined ? "" : `${signals} signal${signals === 1 ? "" : "s"}`].filter(Boolean).join(", ");
}

let listed_runs = "";
const ticked = new Set(); // runs ticked for Delete
let last_ticked = null;
// the runs, the newest first: the one going is there before it has written anything
function target() {
    return picked ?? monitor.folder;
}

function list_runs() {
    const all = [...new Set([...going ? [going] : [], ...runs, ...unread])].sort().reverse(); // (a name begins with its time)
    if (monitor.folder !== shown_run) { shown_run = monitor.folder; picked = null; }
    if (picked !== null && !all.includes(picked)) picked = null;
    const of = target();
    $("run-actions").hidden = !runs.includes(of) && !unread.includes(of);
    $("run-load").disabled = of === monitor.folder || unread.includes(of);
    for (const name of ticked) if (!all.includes(name) || name === going) ticked.delete(name);
    $("run-delete").disabled = !ticked.size;
    $("run-delete").title = ticked.size ? "delete the ticked runs" : "tick the runs to delete first";
    const gone = all.filter(n => n !== going); // (the running one is stopped first, not deleted)
    $("run-delete").textContent = ticked.size ? `Delete ${ticked.size}…` : "Delete…";
    $("run-all").checked = gone.length > 0 && ticked.size === gone.length;
    $("run-all").indeterminate = ticked.size > 0 && ticked.size < gone.length;
    $("run-settings").disabled = !begun[of];
    $("run-settings").title = begun[of] ? "put the radio, file or recording it read, and how, into Source"
        : "this run has none kept (it is older, or was started in a shell)";
    // (they keep what is loaded: not offered while another is picked)
    $("run-downloads").hidden = !monitor.folder || of !== monitor.folder;
    const now = JSON.stringify([all, going, run_paused, monitor.folder, of, labels, summaries, unread, [...ticked]]);
    if (now === listed_runs) return; // (a list drawn again while pressed would miss its click)
    listed_runs = now;
    $("run-list").replaceChildren(...all.map(name => {
        const item = document.createElement("li"), b = document.createElement("button"), box = document.createElement("input");
        box.type = "checkbox";
        box.checked = ticked.has(name);
        box.title = "tick to delete (shift: a range)";
        box.addEventListener("click", e => {
            const from = all.indexOf(last_ticked), to = all.indexOf(name);
            for (const n of e.shiftKey && from >= 0 ? all.slice(Math.min(from, to), Math.max(from, to) + 1) : [name])
                box.checked ? ticked.add(n) : ticked.delete(n);
            last_ticked = name;
            list_runs();
        });
        const {what, when} = named(name), came = summaries[name] ?? {};
        const on = came.cf ? `${Number((came.cf / 1e6).toFixed(4))} MHz` : what;
        b.type = "button";
        b.title = name;
        b.classList.toggle("chosen", name === of);
        for (const [text, cls] of [[when, "muted"], [labels[name] ?? on, "what"], [unread.includes(name) ? "read nothing" : lasted(came), "muted"], [name === going ? (run_paused ? "paused" : "running") : name === monitor.folder ? "loaded" : "", "tag"]]) {
            const part = document.createElement("span");
            part.textContent = text;
            part.className = cls;
            b.append(part);
        }
        b.addEventListener("click", () => { picked = name; list_runs(); });
        if (name !== going) item.append(box);
        item.append(b);
        return item;
    }));
    if (!all.length) $("run-list").textContent = "none yet";
}

let built = "";
// the radio's controls (the run's "controls": pysdrlib's), shown while the run going is the one looked at
function radio() {
    const list = going && monitor.folder === going ? monitor.controls ?? [] : [];
    $("sec-radio").hidden = !list.length;
    if (!list.length) return;
    const shape = JSON.stringify(list.map(c => [c.key, c.kind, c.choices, c.group, c.advanced, c.label]));
    if (shape !== built) {
        built = shape;
        build_controls(list);
    }
    const values = Object.fromEntries(list.map(c => [c.key, c.value]));
    for (const c of list) {
        const row = $("radio-controls").querySelector(`[data-key="${CSS.escape(c.key)}"]`);
        const [input, slider] = row.querySelectorAll("input, select");
        const unused = !!c.when && !c.when.slice(1).includes(values[c.when[0]]);
        for (const e of [input, slider]) if (e) e.disabled = unused;
        if (input !== document.activeElement) {
            if (c.kind === "bool") input.checked = !!c.value;
            else input.value = typeof c.value === "number" ? +c.value.toFixed(4) : c.value ?? "";
        }
        if (slider && slider !== document.activeElement) slider.value = Number(c.value) || 0;
    }
    const said = monitor.control;
    $("control-said").textContent = said?.text ?? "";
    $("control-said").className = said && !said.ok ? "warning" : "muted";
}

function build_controls(list) {
    const make = (tag, props = {}) => Object.assign(document.createElement(tag), props);
    const row = c => {
        const label = make("label", {className: "control", title: c.doc ?? ""});
        label.dataset.key = c.key;
        label.append(make("span", {textContent: c.unit ? `${c.label} [${c.unit}]` : c.label}));
        const send = value => shell.send({type: "tune", key: c.key, value});
        let input;
        if (c.kind === "choice") {
            input = make("select");
            input.append(...c.choices.map(o => make("option", {value: o, textContent: o})));
        } else input = make("input", {type: c.kind === "bool" ? "checkbox" : "text", autocomplete: "off", spellcheck: false});
        input.addEventListener("change", () => send(c.kind === "bool" ? input.checked : input.value.trim()));
        label.append(input);
        if (c.key === "gain") { // (the whole range under the number)
            const slider = make("input", {type: "range", min: 0, max: 1, step: 0.01});
            slider.addEventListener("change", () => send(slider.value));
            label.append(slider);
        }
        return label;
    };
    const groups = list => ["Tuning", "Gain", "Clock", "DDC", "Corrections", "Radio"].flatMap(group => {
        const of = list.filter(c => (c.group ?? "Radio") === group);
        return of.length ? [make("h5", {textContent: group}), ...of.map(row)] : [];
    });
    const rest = list.filter(c => c.advanced);
    const more = make("details");
    more.append(make("summary", {textContent: "More settings"}), ...groups(rest));
    $("radio-controls").replaceChildren(...list.filter(c => !c.advanced).map(row), ...rest.length ? [more] : []);
}

// a count as people read it: 2.40 M, 512 k
const size_of = n => n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(0)} MB` : `${Math.max(1, Math.round(n / 1e3))} kB`;
const short = n => n >= 1e9 ? `${(n / 1e9).toFixed(2)} G` : n >= 1e6 ? `${(n / 1e6).toFixed(2)} M` : n >= 1e3 ? `${(n / 1e3).toFixed(0)} k` : `${n.toFixed(0)} `;

// the source's state as the run last said it, a problem in color
function health() {
    const h = monitor.health, box = $("health");
    box.hidden = !h;
    if (!h) return;
    const chips = [];
    const chip = (text, bad, title) => {
        const e = document.createElement("span");
        e.textContent = text;
        e.title = title;
        if (bad) e.className = "warning";
        chips.push(e);
    };
    chip(`${short(h.samples)}samples`, false, "read from the source so far");
    // (a radio's samples come at its rate: fewer is a loss or a stall)
    if (h.rate) chip(`${short(h.rate)}S/s`, !monitor.ended && going === monitor.folder && h.rate < 0.9 * monitor.Fs, "as they came, of late");
    if (h.peak_dbfs !== null) chip(`peak ${h.peak_dbfs.toFixed(0)} dBFS`, h.peak_dbfs > -0.5, "the strongest sample of late, of full scale");
    if (h.gain_db !== null) chip(`gain ${h.gain_db.toFixed(0)} dB`, false, "what the radio is set to");
    chip(h.lost ? `${h.lost.toLocaleString()} lost` : "none lost", !!h.lost, "samples the radio or the processing could not take in time");
    if (h.overload) chip(`overload ${(h.overload * 100).toPrecision(2)}%`, true, "the converter at full scale: lower the gain");
    if (h.unlocked) chip("not locked", true, "the radio's reference or LO is not locked");
    box.replaceChildren(...chips);
}

// whether the run going reads a file or a recording: it can't stall as a radio does, and is as slow as the run is
const fixed_source = () => ["file", "capture"].includes(settings?.from);
let stopping = false; // Stop was pressed and the run has not ended

// the run's state and what can be done to it
function status() {
    const waited = Math.round((performance.now() - since) / 1000);
    const starting = !!going && !runs.includes(going); // (a run writes nothing until its radio is open)
    const quiet = going && !starting && !run_paused && monitor.folder === going && !monitor.ended && waited >= QUIET;
    const [word, dot] = starting ? ["Starting", "waiting"] : going ? (run_paused ? ["Paused", "waiting"] : ["Running", "running"])
        : failed ? ["Failed", "failed"] : last_code !== null ? ["Stopped", ""] : ["Idle", ""];
    $("run-word").textContent = word;
    $("run-dot").className = `status ${dot}`;
    $("run-about").textContent = going ? named(going).what + (starting ? `, ${waited} s` : "") : "";
    $("source-for").textContent = going ? "for the next run" : "what Start reads";
    $("start-run").hidden = !!going;
    if (!going) stopping = false;
    $("halt").hidden = !going;
    $("halt").disabled = stopping;
    $("halt").textContent = stopping ? "Stopping…" : "■ Stop";
    $("halt").title = stopping ? "asked to end: it writes what it has first, which can take up to 30 s" : "end the run; it stays under Runs";
    $("pause").hidden = !going || starting;
    $("pause").textContent = run_paused ? "▶ Resume" : "❚❚ Pause";
    const why_not = going ? "" : blocked();
    $("start-run").disabled = !!why_not;
    $("empty-start").disabled = !!why_not || !!going;
    $("empty-why").textContent = why_not || "";
    const text = starting ? `${said_last || "loading"}. A radio can take 20 s to open.`
        : quiet && stopping ? `Stopping: the run is writing what it has (${waited} s).`
        : quiet && fixed_source() ? `Nothing new for ${waited} s: the run is reading or identifying the ${settings.from === "file" ? "file" : "recording"}.`
        : quiet ? `Nothing new for ${waited} s: the run is busy, or its source has stalled.`
        : failed ? said_last
        : !going && last_code !== null && said_last && unread.includes([...runs, ...unread].sort().at(-1)) ? `Nothing was read: ${said_last}` // (a file too short to monitor: the run left nothing under Runs)
        : why_not || (!going && last_code !== null ? "That run is saved, under Runs. Start begins a new one." : "");
    const box = $("run-status");
    box.hidden = !text;
    box.textContent = text;
    box.className = (quiet && !stopping && !fixed_source()) || failed ? "warning" : "muted";
    const differ = changes();
    $("changed").hidden = !differ.length;
    $("changed").querySelector("span").textContent = `Changed since the start: ${differ.map(k => NAMES[k]).join(", ")}.`;
}
setInterval(status, 1000);

const HEARD = {
    state: folder,
    update: folder,
    work,
    recorded: msg => {
        $("captures").value = msg.name;
        $("recorded").textContent = msg.text;
        shell.choose("capture"); // (to open it, or monitor it)
    },
    messages: msg => {
        heard.set(msg.id, [...msg.reset ? [] : heard.get(msg.id) ?? [], ...msg.items].slice(-MESSAGES));
        if (msg.id === chosen) addMessages(msg.items, msg.reset);
    },
    error: msg => {
        if (msg.asked === "figure" && run_plot?.body.isConnected) plot_empty(msg.text);
        else $("note").textContent = msg.text;
    },
    figure: msg => plotted(msg),
};
const handle = msg => HEARD[msg.type]?.(msg);

// ---- plots of the run shown (rpps.ui.figures), asked for again while they are open and the run goes
const RUN_PLOTS = {persistence: "persistence", bursts: "bursts", time_plan: "burst time plan", burst_stats: "burst statistics"};
const AGAIN = 2000; // ms
let run_plot = null; // {p, body, timer} while the dialog is open
function ask_plot() {
    if (run_plot && shell.online()) shell.send({type: "figure", plot: run_plot.p.type, opts: {...run_plot.p.opts[run_plot.p.type], view: run_plot.p.view ?? undefined}});
}
function plotted(msg) {
    if (run_plot?.p.type !== msg.plot || !run_plot.body.isConnected) return;
    const fig = msg.figure;
    if (!fig?.panels?.length && fig?.note) { plot_empty(fig.note); return; } // (nothing to draw: said in words, in the middle)
    run_plot.body.hidden = false;
    if (run_plot.empty) run_plot.empty.hidden = true;
    figures.draw(run_plot.p, run_plot.body, new TextEncoder().encode(JSON.stringify(msg.figure)).buffer);
}
// what the dialog of the run's plots says in place of a plot it has nothing to draw for
function plot_empty(text) {
    run_plot.body.hidden = true;
    if (!run_plot.empty) { run_plot.empty = el("p", "", "run-plot-empty muted"); run_plot.body.before(run_plot.empty); }
    run_plot.empty.textContent = text;
    run_plot.empty.hidden = false;
}
function plot_of(type) {
    const p = {type, opts: run_plot.p?.opts ?? {}, view: null}, body = el("div", undefined, "content run-figure");
    figures.mount(p, body, {changed: ask_plot, again: ask_plot, pick: {}, menu: () => []});
    Object.assign(run_plot, {p, body});
    return body;
}
function open_plots() {
    run_plot = {timer: setInterval(() => {
        if (!run_plot.body.isConnected || !run_plot.body.closest("dialog")?.open) { clearInterval(run_plot.timer); run_plot = null; }
        else if (!monitor.ended) ask_plot();
    }, AGAIN)};
    const menu = el("select", undefined, "run-plot");
    menu.append(...Object.entries(RUN_PLOTS).map(([value, text]) => Object.assign(el("option", text), {value})));
    let body = plot_of("persistence");
    menu.addEventListener("change", () => {
        run_plot.empty?.remove();
        run_plot.empty = null;
        const next = plot_of(menu.value);
        body.replaceWith(next);
        body = next;
        ask_plot();
    });
    sheet.show("Plots of this run", menu, body);
    ask_plot();
}
$("run-plots").addEventListener("click", open_plots);

// the spectrum and map at the next frame; the rest too, at most every SLOW unless it was asked for now
function redraw(now = true) {
    const due = now ? 0 : Math.max(0, listed + SLOW - performance.now());
    if (now) { clearTimeout(slow); slow = null; }
    if (slow === null) slow = setTimeout(() => { slow = null; listed = performance.now(); header(); table(); detail(); }, due);
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; spectrum(); map(); });
}

const received = s => s.folder !== null;
const kindOf = s => received(s) ? "received" : s.profile || s.analog ? "identified" : "";
const there = s => s.present && !monitor.ended;
// with no center frequency said, offsets in kHz
const unit = () => monitor.cf ? "MHz" : "kHz";
const at = offset => monitor.cf ? ((monitor.cf + offset) / 1e6).toFixed(4) : (offset / 1e3).toFixed(1).replace(/^-(0\.0)$/, "$1"); // (no "-0.0")
const mhz = s => s.offset === null ? "?" : at(s.offset);

// why a signal is not identified (identify's "stage: detail") in words
const WHY = {acquire: "no symbol rate or modulation found", demodulate: "could not be demodulated", timing: "symbol timing not recovered",
             carrier: "carrier not recovered", fec: "modulation read, code not known", frame: "bits read, no framing found",
             check: "frames found, no check confirms them", identify: "identification failed"};
const why = (text, s = null) => text.startsWith("fec") && s && s.baud ? `modulation read at ${short(s.baud)}Bd, code not known` : WHY[text.split(":")[0]] ?? text;

function what(s) {
    if (s.profile) return s.state && s.state !== "locked" ? `${s.profile} (${s.state})` : s.profile;
    if (s.analog) return s.analog;
    if (s.unsolved) return why(s.unsolved, s);
    return going && going === monitor.folder && !monitor.ended && there(s) ? "identifying…" : ""; // (a run going has not looked at it yet)
}

// what run is shown, over its spectrum (the line across the page's top says nothing here)
function header() {
    if (!shell.is("monitor")) return;
    for (const id of ["folder", "source", "clock", "counts"]) $(id).textContent = "";
    const {what, when} = monitor.folder ? named(monitor.folder) : {what: "no run shown", when: ""};
    $("shown-name").textContent = labels[monitor.folder] ?? what;
    $("shown-name").title = monitor.folder;
    const rate = monitor.Fs ? [`${monitor.cf ? `${(monitor.cf / 1e6).toFixed(3)} MHz, ` : ""}${(monitor.Fs / 1e6).toFixed(3)} MS/s`] : [];
    const length = monitor.folder ? [(monitor.time < 1 ? `${(monitor.time * 1e3).toFixed(0)} ms` : `${monitor.time.toFixed(0)} s`) + (monitor.ended ? ", ended" : "")] : [];
    $("shown-about").textContent = [...when ? [when] : [], ...rate, ...length].join(" · ");
    let now = 0, got = 0;
    const kept = [...signals.values()].filter(s => !s.folded); // (one a station took in is not one more)
    for (const s of kept) { now += there(s); got += received(s); }
    $("shown-counts").textContent = monitor.folder ? `${kept.length} signal${kept.length === 1 ? "" : "s"}, ${now} there now, ${got} received` : "";
    $("empty").hidden = !!monitor.folder;
    $("empty").parentElement.classList.toggle("no-run", !monitor.folder); // (with nothing shown, the map and table are not drawn empty)
    $("back-running").hidden = !going || !runs.includes(going) || monitor.folder === going;
}

// the table, its rows kept and changed in place: one being clicked or focused stays where it is
// a column's value, to sort the table by it
const SORTS = {id: s => s.id, offset: s => s.offset ?? -Infinity, width: s => s.width ?? -1, snr: s => s.snr ?? -999,
               what: s => what(s).toLowerCase(), messages: s => s.messages ?? 0, failed: s => s.failed ?? 0};
let sorted = {key: null, down: false}; // the column the table is sorted by (none: the best first)
function table() {
    const show = $("show").value, words = $("signal-filter").value.toLowerCase().split(/\s+/).filter(Boolean);
    const list = [...signals.values()].filter(s => !s.folded && (show === "all" || (show === "present" ? there(s) : show === "identified" ? s.profile || s.analog || received(s) : received(s)))
        && words.every(w => `${s.id} ${mhz(s)} ${what(s)}`.toLowerCase().includes(w)));
    if (sorted.key) {
        const by = SORTS[sorted.key];
        list.sort((a, b) => (by(a) < by(b) ? -1 : by(a) > by(b) ? 1 : a.id - b.id) * (sorted.down ? -1 : 1));
    } else list.sort((a, b) => received(b) - received(a) || b.good - a.good || !!b.profile - !!a.profile ||
        b.present - a.present || (b.snr ?? -999) - (a.snr ?? -999) || a.id - b.id);
    for (const th of $("signal-head").querySelectorAll("th")) th.setAttribute("aria-sort", th.dataset.sort !== sorted.key ? "none" : sorted.down ? "descending" : "ascending");
    $("shown").textContent = list.length > ROWS ? `the first ${ROWS} of ${list.length}` : `${list.length}`;
    $("table-unit").textContent = unit();
    // widths in the unit that reads well for the widest of them: Hz for a narrow set, MHz for a wide one
    const widest = Math.max(0, ...list.map(s => s.width ?? 0));
    const [wunit, wdiv, wdigits] = widest >= 2e6 ? ["MHz", 1e6, 2] : widest < 2e3 ? ["Hz", 1, 0] : ["kHz", 1e3, 1];
    $("width-unit").textContent = wunit;
    const body = $("signals"), shown = list.slice(0, ROWS), keep = new Set();
    let before = body.firstElementChild;
    for (const s of shown) {
        let row = lines.get(s.id);
        if (!row) {
            row = document.createElement("tr");
            row.dataset.id = s.id;
            for (let i = 0; i < 7; i++) row.append(document.createElement("td"));
            plotting.keys(row, () => choose(s.id));
            row.addEventListener("contextmenu", e => {
                const now = signals.get(s.id);
                choose(s.id);
                context(e, [["Open in Workbench", () => open_signal(now), !(now.capture || now.source)],
                            ["Try again", () => shell.send({type: "retry", id: now.id}), !!now.profile],
                            ["Copy frequency", () => navigator.clipboard.writeText(`${mhz(now)} ${unit()}`), !navigator.clipboard]]);
            });
            lines.set(s.id, row);
        }
        keep.add(row);
        const name = `${there(s) || monitor.ended ? "" : "gone"} ${s.id === chosen ? "chosen" : ""} ${s.profile || s.analog || received(s) ? "" : "unknown"}`;
        if (row.className !== name) row.className = name;
        const cells = [s.id, mhz(s), s.width === null ? "" : (s.width / wdiv).toFixed(wdigits), s.snr === null ? "" : s.snr.toFixed(0),
            what(s), s.messages || "", s.failed || ""];
        cells.forEach((text, i) => {
            const cell = row.cells[i], said = String(text);
            if (cell.textContent !== said) cell.textContent = said;
            if (i !== 4) return;
            if (cell.className !== kindOf(s)) cell.className = kindOf(s);
            const full = !s.profile && s.unsolved ? s.unsolved : "";
            if (cell.title !== full) cell.title = full;
        });
        if (row !== before) body.insertBefore(row, before);
        else before = row.nextElementSibling;
    }
    for (const row of [...body.children]) if (!keep.has(row)) row.remove();
}

const color = name => getComputedStyle(document.body).getPropertyValue(name);
const colors = () => ({received: color("--success"), identified: color("--info"), "": color("--highlight")});

// a canvas as large as it is shown, cleared -> [its context, width, height, pixels a CSS pixel]
function cleared(canvas) {
    const ratio = window.devicePixelRatio || 1;
    const w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const g = canvas.getContext("2d");
    g.clearRect(0, 0, w, h);
    g.font = `${11 * ratio}px Arial`;
    return [g, w, h, ratio];
}

// an offset [Hz] across a canvas w wide, and the offset a share of the way across
const across = (f, w) => (f / monitor.Fs + 0.5 - band[0]) / (band[1] - band[0]) * w;
const offset_at = x => (band[0] + x * (band[1] - band[0]) - 0.5) * monitor.Fs;

// the frequencies across, along the bottom
function frequencies(g, w, h, ratio) {
    g.fillStyle = color("--text-muted");
    const fine = Math.max(2, Math.ceil(Math.log10(4e6 / ((band[1] - band[0]) * monitor.Fs))));
    for (let i = 0; i <= 4; i++) {
        g.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
        const f = offset_at(i / 4);
        g.fillText((monitor.cf ? ((monitor.cf + f) / 1e6).toFixed(fine) : (f / 1e3).toFixed(1)) + (i === 4 ? ` ${unit()}` : ""),
                   i / 4 * w, h - 3 * ratio);
    }
    g.textAlign = "left";
}

const middle = values => Float32Array.from(values).sort()[values.length >> 1];

const boxed = () => [...signals.values()].filter(s => !s.folded).filter(s => {
    if (there(s)) dropped.delete(s.id); // (back: its box is held again when it next goes)
    return s.offset !== null && (there(s) || $("hold-boxes").checked && !dropped.has(s.id));
});

// the spectrum as it is now: its mean and, faint, its peaks; the holds asked for; the signals boxed
function spectrum() {
    const canvas = $("spectrum");
    canvas.hidden = $("spectrum-bar").hidden = !rows.length || !monitor.Fs;
    if (canvas.hidden) return;
    const [g, w, h, ratio] = cleared(canvas);
    const {mean, peak} = rows.at(-1), foot = h - 16 * ratio;
    const most = $("hold-max").checked ? held.max : null, least = $("hold-min").checked ? held.min : null;
    // (the scale in steps of 5 dB: it holds still while the numbers move)
    const strongest = rows.slice(-50).reduce((a, r) => Math.max(a, r.top), most ? most.reduce((a, b) => Math.max(a, b)) : -Infinity);
    const lo = 5 * Math.floor((middle(least ?? mean) - 6) / 5), hi = 5 * Math.ceil(Math.max(lo + SPAN[0], strongest + 3) / 5);
    const y = v => foot * (hi - v) / (hi - lo), paint = colors();
    g.fillStyle = color("--text-muted");
    g.strokeStyle = color("--border-muted");
    const step = [10, 20, 50, 100].find(d => (hi - lo) / d <= 6) ?? 200; // (as many lines as can be read)
    for (let v = Math.ceil(lo / step) * step; v < hi; v += step) {
        g.beginPath();
        g.moveTo(0, y(v));
        g.lineTo(w, y(v));
        g.stroke();
        g.fillText(`${v} dB`, 4 * ratio, y(v) - 2);
    }
    // (the holds beneath and the live view on top; the live view's peaks dotted)
    const lines = [[most, 0.9, "--trace-max", [], 1.5], [least, 0.9, "--trace-min", [], 1.5], [peak, 0.3, "--trace-live", [1, 3], 1],
                   [mean, 1, "--trace-live", [], 1.5]];
    for (const [values, alpha, name, dash, width] of lines) {
        if (!values) continue;
        // (a column of pixels shows the strongest bin in it)
        const first = Math.floor(band[0] * values.length), count = Math.max(2, Math.ceil(band[1] * values.length) - first);
        const cols = Math.min(w, count), top = new Float32Array(cols).fill(-Infinity);
        for (let i = 0; i < count; i++) {
            const c = Math.floor(i * cols / count);
            top[c] = Math.max(top[c], values[first + i]);
        }
        g.globalAlpha = alpha;
        g.strokeStyle = color(name);
        g.lineWidth = width * ratio;
        g.setLineDash(dash.map(d => d * ratio));
        g.beginPath();
        top.forEach((v, i) => i ? g.lineTo((i + 0.5) * w / cols, y(v)) : g.moveTo(0.5 * w / cols, y(v)));
        g.stroke();
        g.setLineDash([]);
        g.lineWidth = ratio;
        g.globalAlpha = 1;
    }
    if ($("boxes").checked) boxes(g, w, foot, ratio, y, paint);
    frequencies(g, w, h, ratio);
}

// each signal from just over its strongest down to the foot, numbered where there is room
// a signal that comes and goes is boxed burst by burst, as measured; another from when it appeared to when it went
function boxed_as(span) {
    const s = signals.get(span.id);
    return !!s && !s.folded && span.offset !== null && (span.burst || !s.bursty);
}

function boxes(g, w, foot, ratio, y, paint) {
    const {mean} = rows.at(-1), bins = mean.length;
    const bin = f => Math.max(0, Math.min(bins - 1, Math.floor((f / monitor.Fs + 0.5) * bins)));
    let free = [0, 0]; // where the last number of each of two lines ended
    for (const s of boxed().sort((a, b) => a.offset - b.offset)) {
        const wide = Math.max(2, across(s.offset + s.width, w) - across(s.offset, w)), left = across(s.offset, w) - wide / 2;
        if (left > w || left + wide < 0) continue;
        const strongest = (there(s) ? mean : held.max).subarray(bin(s.offset - s.width / 2), bin(s.offset + s.width / 2) + 1).reduce((a, b) => Math.max(a, b));
        const top = Math.max(1, Math.min(foot - 8 * ratio, y(strongest) - 6 * ratio));
        g.strokeStyle = g.fillStyle = s.id === chosen ? color("--text") : paint[kindOf(s)];
        g.setLineDash(there(s) ? [] : [4 * ratio, 3 * ratio]);
        g.globalAlpha = s.id === chosen ? 0.25 : 0.08;
        g.fillRect(left, top, wide, foot - top);
        g.globalAlpha = there(s) || s.id === chosen ? 1 : 0.5;
        g.lineWidth = (s.id === chosen ? 2 : 1) * ratio;
        g.strokeRect(left, top, wide, foot - top);
        const line = left >= free[0] ? 0 : left >= free[1] ? 1 : null;
        if (line !== null) {
            const at = Math.max((11 + 11 * line) * ratio, top - (2 + 11 * line) * ratio);
            g.fillText(`${s.id}`, left, at);
            free[line] = left + g.measureText(`${s.id} `).width;
        }
        g.globalAlpha = 1;
    }
    g.setLineDash([]);
    g.lineWidth = 1;
}

const SHADES = Uint32Array.from({length: 256}, (_, v) => { // (the colors as an image's pixels, little end first; plots.js loads first)
    const [r, gr, b] = shell.shade(v);
    return (255 << 24 | b << 16 | gr << 8 | r) >>> 0;
});

// the waterfall brought up to the rows held: the new ones added at its foot, all colored again only when the noise
// floor or the strongest of them has moved
function waterfall() {
    const bins = rows.at(-1).peak.length;
    const floor = middle(rows.at(-1).peak) - 3;
    const most = rows.reduce((a, r) => Math.max(a, r.top), -Infinity);
    const span = Math.min(SPAN[1], Math.max(SPAN[0], most - floor));
    const all = !drawn || image.width !== bins || fresh >= rows.length ||
        Math.abs(floor - drawn.floor) > 3 || Math.abs(span - drawn.span) > 5;
    if (!all && !fresh) return;
    if (all) { drawn = {floor, span}; image.width = bins; image.height = ROWS_HELD; }
    const added = rows.slice(all ? 0 : -fresh), g = image.getContext("2d");
    fresh = 0;
    if (!all) g.drawImage(image, 0, -added.length);
    const pixels = new ImageData(bins, added.length), out = new Uint32Array(pixels.data.buffer);
    added.forEach((r, row) => {
        for (let i = 0; i < bins; i++)
            out[row * bins + i] = SHADES[Math.min(255, Math.max(0, 255 * (r.peak[i] - drawn.floor) / drawn.span)) | 0];
    });
    g.putImageData(pixels, 0, ROWS_HELD - added.length);
}

// the time the map spans: with a spectrum, that of its rows up to the span chosen, then rolling; else the whole run
function times() {
    const first = rows.length ? Math.max(0, rows[0].time - (rows[1] ? rows[1].time - rows[0].time : rows[0].time)) : 0;
    const to = Math.max(first + 1e-3, rows.length ? rows.at(-1).time : monitor.time); // (with a spectrum, its newest row is at the top: not the run's clock, which can be ahead)
    const from = rows.length ? Math.max(first, to - Number($("span").value)) : 0;
    return [from, to];
}

// how long ago, down the left, and how much is shown, at the foot
function ages(g, h, ratio, from, to) {
    const step = TICKS.find(s => (to - from) / s <= 6) ?? TICKS.at(-1);
    const said = (text, y) => {
        g.fillStyle = color("--bg-dark");
        g.globalAlpha = 0.7;
        g.fillRect(0, y - 11 * ratio, g.measureText(text).width + 8 * ratio, 14 * ratio);
        g.globalAlpha = 1;
        g.fillStyle = color("--text");
        g.fillText(text, 4 * ratio, y);
    };
    const length = to - from;
    said(`${length < 10 ? length.toFixed(1) : Math.round(length)} s shown`, h - 4 * ratio);
    for (let ago = step; ago < length; ago += step) {
        const y = h * ago / length;
        if (y > h - 20 * ratio) break;
        g.fillStyle = color("--text");
        g.fillRect(0, y, 6 * ratio, ratio);
        said(`-${ago} s`, y - 2 * ratio);
    }
}

function map() {
    const canvas = $("map"), [g, w, h, ratio] = cleared(canvas);
    if (!monitor.Fs || !monitor.time) return;
    const [from, to] = times(), paint = colors();
    const x = f => across(f, w), y = t => (to - t) / (to - from) * h; // (the newest at the top)
    if (rows.length) {
        waterfall();
        g.imageSmoothingEnabled = false;
        g.globalCompositeOperation = "lighten"; // (several rows to a pixel: the brightest shows, a short burst with it)
        let before = from; // (a row is of the time since the one before it: drawn above that one)
        rows.forEach((r, i) => {
            if (r.time <= from) return; // (rolled off)
            g.drawImage(image, band[0] * image.width, ROWS_HELD - rows.length + i, (band[1] - band[0]) * image.width, 1,
                        0, y(r.time), w, Math.max(1, y(before) - y(r.time)));
            before = r.time;
        });
        g.globalCompositeOperation = "source-over";
    }
    // the unknown first and faint: many fragments of one thing must not hide what is read
    const rank = span => ["", "identified", "received"].indexOf(kindOf(signals.get(span.id)));
    const drawn = [...spans.values()].filter(span => boxed_as(span) && (span.to ?? to) >= from);
    for (const span of drawn.sort((a, b) => rank(a) - rank(b))) {
        const kind = kindOf(signals.get(span.id));
        const wide = Math.max(2, across(span.offset + span.width, w) - across(span.offset, w)), top = y(Math.min(span.to ?? to, rows.length ? rows[rows.length - 1].time : to));
        const box = [x(span.offset) - wide / 2, top, wide, Math.max(2, y(Math.max(from, span.from)) - top)];
        g.globalAlpha = kind ? 1 : rows.length ? 0.7 : 0.35;
        g.fillStyle = g.strokeStyle = span.id === chosen ? color("--text") : paint[kind];
        g.lineWidth = (span.id === chosen ? 2 : 1) * ratio;
        if (rows.length) g.strokeRect(...box); // (over the waterfall: round the signal, which shows)
        else {
            g.fillStyle = paint[kind];
            g.fillRect(...box);
            if (span.id === chosen) g.strokeRect(...box);
        }
    }
    if (drawn_box) { // (a box of the user's: dashed, brighter than the signals')
        const b = drawn_box, top = y(Math.min(b.to, to)), bottom = y(Math.max(b.from, from));
        g.globalAlpha = 1;
        g.strokeStyle = color("--info");
        g.lineWidth = 2 * ratio;
        g.setLineDash([6 * ratio, 4 * ratio]);
        g.strokeRect(x(b.low), top, x(b.high) - x(b.low), Math.max(2, bottom - top));
        g.setLineDash([]);
    }
    g.globalAlpha = 1;
    g.lineWidth = 1;
    ages(g, h, ratio, from, to);
    if (!rows.length) frequencies(g, w, h, ratio); // (else the spectrum above says them)
}

// what a signal the Monitor could not identify may be, by the stage it stopped at (the stage itself is the line's title)
const ADVICE = {acquire: "No symbol rate or modulation was found. It may be noise, too short to read, or a kind the Monitor does not know.",
                demodulate: "Its modulation could not be demodulated. It may be too weak, or a modulation without a definition.",
                timing: "Its symbols were found, but not when to sample them.", carrier: "Its modulation was found, but not the carrier.",
                fec: "Its modulation was read, but no code that fits is known.",
                frame: "Its bits were read, but no framing was found.",
                check: "Frames were found, but no check confirms them.", identify: "Identification did not finish."};
// the handoff to the workbench: what the Monitor made of a signal, for the page that opens it
const origin = s => `From the Monitor: signal ${s.id} of ${monitor.folder ? named(monitor.folder).what : "the run"}, ${mhz(s)} ${unit()}` +
    (s.width !== null ? `, ${freq(s.width)} wide` : "") + (s.snr !== null ? `, SNR ${s.snr.toFixed(0)} dB` : "") + ". " +
    (s.profile ? `The Monitor read it as ${s.profile}: Options will offer that profile.`
     : s.analog ? `The Monitor read it as ${s.analog}: an analog signal, with no data to receive.`
     : s.unsolved ? `The Monitor could not identify it (${why(s.unsolved, s)}): try Options, or pick steps.` : "The Monitor has not identified it yet: try Options.");

const open_signal = s => { $("note").textContent = ""; shell.handoff = {text: origin(s), at: Date.now()}; shell.send({type: "take", id: s.id}); };

function detail() {
    const s = chosen === null ? null : signals.get(chosen);
    const box = $("detail");
    if (!s) return;
    $("message-bar").hidden = !(s.messages > 0); // (there is nothing to filter before a message)
    // each section's [label, value, class of the value]; one with no value is left out
    const measured = [["Width", s.width !== null && freq(s.width)], ["SNR", s.snr !== null && `${s.snr.toFixed(1)} dB`],
        ["Symbol rate", s.baud && freq(s.baud, "Bd")], ["On", s.duty !== null && `${(s.duty * 100).toFixed(0)}% of the time`]];
    const got = !received(s) ? [] : [["Messages", `${s.messages}`], ["Good", `${s.good}`, s.good > 0 && "received"],
        ["Failed", `${s.failed}`, s.failed > 0 && "danger"], ["Bits", `${s.bits}`], ["Dropped", s.dropped && `${s.dropped} samples`, "warning"]];
    const advice = !s.profile && s.unsolved ? (ADVICE[s.unsolved.split(":")[0]] ?? s.unsolved) : "";
    const hint = s.capture ? (s.profile || s.analog ? "" : "The Workbench can search for what is missing.")
        : s.source ? "No samples of it were kept: the Workbench opens the file the run read, cut to this signal."
        : there(s) ? "No samples of it yet: they are kept once the run has identified it."
        : "No samples of it were kept, so it cannot be opened in the Workbench. Run rpps monitor with --keep, or start the run from this page.";
    const badges = [there(s) ? "there now" : "gone", ...s.state ? [s.state] : []];
    const now = JSON.stringify([mhz(s), s.id, s.profile, s.analog, badges, s.why, measured, got, s.summary, advice, hint, s.capture, s.source, s.messages > 0]);
    if (now === detailed) { plot_signal(); return; } // (a button drawn again while pressed would miss its click)
    detailed = now;
    box.className = "";
    const make = (tag, name, text) => {
        const node = document.createElement(tag);
        if (name) node.className = name;
        if (text !== undefined) node.textContent = text;
        return node;
    };
    const section = (label, ...held) => {
        const part = make("section");
        part.append(make("div", "group-name", label), ...held);
        return part;
    };
    const fields = rows => {
        const list = make("dl");
        for (const [label, value, color] of rows)
            if (value) list.append(make("dt", "", label), make("dd", color || "", value));
        return list;
    };
    const head = make("header");
    const title = make("h3", "", `${mhz(s)} ${unit()}`);
    const who = make("div", `profile ${kindOf(s) || "muted"}`, s.profile ?? s.analog ?? "not identified");
    const tags = make("div", "tags");
    tags.append(make("span", "muted", `Signal ${s.id}`),
        ...badges.map(text => make("span", `tag${text === "failed" ? " danger" : text === "there now" ? " received" : ""}`, text)));
    head.append(title, who, tags);
    if (s.why) head.append(make("div", s.state === "failed" ? "danger" : "muted", s.why));
    const plot = document.createElement("canvas");
    plot.id = "detail-plot";
    plot.title = "the spectrum round this signal, its box between the lines";
    const parts = [head, ...s.offset !== null ? [plot] : []];
    if (s.summary) {
        const line = make("code", "layers");
        s.summary.split(":").forEach((word, i) => line.append(...i ? [":", make("wbr"), word] : [word])); // (it breaks between layers)
        parts.push(section("Summary", line));
    }
    if (measured.some(row => row[1])) parts.push(section("Signal", fields(measured)));
    if (got.length) parts.push(section("Received", fields(got)));
    if (advice) parts.push(section("Not identified", make("div", "", advice)));
    if (hint) parts.push(make("p", "hint muted", hint));
    box.replaceChildren(...parts);
    plot_signal();
    const actions = document.createElement("div");
    actions.className = "actions";
    box.append(actions);
    if (s.profile) actions.append(button(`About ${s.profile}`, () => shell.part("profiles").about(s.profile)));
    if (s.baud || s.width) actions.append(button(s.profile ? "Why this profile?" : "What could this be?", () => ask_near(s)));
    if (going && monitor.folder === going && !s.profile && !s.analog && !received(s) && there(s)) { // (a run going has read nothing of it)
        const again = document.createElement("button");
        again.type = "button";
        again.textContent = "Try again";
        again.title = "have the run identify it once more now: as it is stronger or has been there longer";
        again.addEventListener("click", () => { $("note").textContent = ""; shell.send({type: "retry", id: s.id}); });
        actions.append(again);
    }
    const of = () => ({id: s.id});
    const downloads = document.createElement("div"); // (a row of its own, below what to do with the signal)
    downloads.className = "actions";
    if (s.messages > 0) downloads.append(shell.downloader("pcap", "its packets, for Wireshark", "signal-pcap", of),
        shell.downloader("messages", "its messages, a JSON object a line", "signal-messages", of));
    if (s.capture) downloads.append(shell.downloader("samples", "its samples as a SigMF recording, in a zip", "signal-samples", of));
    if (downloads.children.length) box.append(downloads);
    if (!s.capture && !s.source) return;
    const take = document.createElement("button");
    take.type = "button";
    take.textContent = "Open in Workbench";
    take.className = "primary";
    take.title = "take this signal's samples apart, step by step";
    take.addEventListener("click", () => open_signal(s));
    actions.prepend(take);
    const help = document.createElement("small");
    help.className = "muted";
    help.textContent = "Open in Workbench: look at it and read it step by step." + (s.capture ? " ⤓ samples: its recording, to keep." : "");
    box.append(help);
}

// the spectrum round the chosen signal, on its panel: the mean and the peaks, its box between two lines
function plot_signal() {
    const canvas = $("detail-plot"), s = chosen === null ? null : signals.get(chosen);
    if (!canvas || !s || s.offset === null || !rows.length || !monitor.Fs) return;
    const [g, w, h, ratio] = cleared(canvas);
    const {mean, peak} = rows.at(-1), n = mean.length, span = Math.max(3 * (s.width ?? 0), monitor.Fs / 100);
    const at = f => Math.round((f / monitor.Fs + 0.5) * n);
    const first = Math.max(0, at(s.offset - span)), last = Math.min(n, at(s.offset + span));
    if (last - first < 2) return;
    const values = [...mean.slice(first, last)], tops = [...peak.slice(first, last)];
    const lo = Math.min(...values) - 3, hi = Math.max(...tops) + 3;
    const x = i => (i + 0.5) * w / values.length, y = v => h * (hi - v) / (hi - lo);
    for (const [line, alpha] of [[tops, 0.35], [values, 1]]) {
        g.globalAlpha = alpha;
        g.strokeStyle = color("--info");
        g.beginPath();
        line.forEach((v, i) => i ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v)));
        g.stroke();
    }
    g.globalAlpha = 1;
    g.strokeStyle = color("--highlight");
    for (const edge of [s.offset - (s.width ?? 0) / 2, s.offset + (s.width ?? 0) / 2]) {
        const px = ((at(edge) - first) + 0.5) * w / values.length;
        g.beginPath();
        g.moveTo(px, 0);
        g.lineTo(px, h);
        g.stroke();
    }
}

function choose(id) {
    chosen = id;
    for (const [at, row] of lines) row.classList.toggle("chosen", at === id); // (at once: a run that has ended draws no more rows)
    $("message-bar").hidden = true; // (shown by `detail` once it has messages)
    listed_messages();
    if (!heard.has(id) && !shell.online()) $("messages").replaceChildren(Object.assign(document.createElement("div"),
        {className: "muted", textContent: "its messages were not looked at before the server went"}));
    shell.send({type: "select", id});
    redraw();
}

function brief(fields) {
    const all = fields || {};
    return Object.entries(all).filter(([k, v]) => typeof v !== "object" && !(`${k}.name` in all))
        .map(([k, v]) => `${k.replace(/\.name$/, "")}=${v}`).join(" ");
}

let paused = false;
const wanted = m => {
    if ($("message-failed").checked && m.crc_ok !== false) return false;
    const words = $("message-filter").value.toLowerCase().split(/\s+/).filter(Boolean);
    if (!words.length) return true;
    const text = `${m.kind} ${brief(m.fields)} ${m.payload} ${JSON.stringify(m.fields)}`.toLowerCase();
    return words.every(w => text.includes(w));
};

function entry_of(m) {
    const entry = document.createElement("details"), head = document.createElement("summary");
    if (m.crc_ok === false) entry.className = "bad";
    head.textContent = `${typeof m.time === "number" ? m.time.toFixed(3) : ""}  ${m.kind ?? ""}  ` +
        `${brief(m.fields) || m.payload || ""}`;
    entry.append(head);
    entry.addEventListener("toggle", () => {
        if (!entry.open || entry.childElementCount > 1) return;
        const body = document.createElement("pre");
        body.textContent = JSON.stringify(m, null, 2);
        if (frames.has(m)) entry.append(frames.opener(m, m.profile ?? signals.get(chosen)?.profile ?? undefined));
        entry.append(body);
    });
    return entry;
}

// the list of the chosen signal's, made again: at a choice, and when what is asked of it changes
function listed_messages() {
    const all = heard.get(chosen) ?? [];
    $("messages").replaceChildren();
    addMessages(all, true);
}

function counted() {
    const all = heard.get(chosen) ?? [], shown = all.filter(wanted).length;
    $("message-count").textContent = shown === all.length ? `${all.length}` : `${shown} of ${all.length}`;
}

// which profiles a signal as measured may be, and why it is not the nearest of the others
let near_of = null;
function ask_near(s) {
    near_of = s.id;
    sheet.show(`What could ${mhz(s)} ${unit()} be?`, el("p", "comparing with every profile…", "muted"));
    shell.send({type: "near", key: s.id, baud: s.baud, bw: s.width, cf: monitor.cf && s.offset !== null ? monitor.cf + s.offset : null});
}
function near_heard(msg) {
    if (msg.key !== near_of) return;
    const s = signals.get(msg.key), title = s ? `What could ${mhz(s)} ${unit()} be?` : "What could this be?";
    if (msg.type === "error") { sheet.show(title, el("p", msg.text, "warning")); return; }
    const row = (name, why) => {
        const li = el("li"), b = button(name, () => { sheet.close(); shell.part("profiles").about(name); });
        li.append(b, el("span", why, "muted"));
        return li;
    };
    const measured = [s?.width ? `${freq(s.width)} wide` : "", s?.baud ? freq(s.baud, "Bd") : "rate not measured"].filter(Boolean).join(" · ");
    const FIRST = 8, fit = el("ul", undefined, "near"), not = el("ul", undefined, "near"), more = [];
    const fits = [...msg.fits].sort((a, b) => (b === s?.profile) - (a === s?.profile));
    const rows = names => names.map(name => row(name, name === s?.profile ? "what the Monitor read it as" : "nothing measured rules it out"));
    fit.append(...rows(fits.slice(0, FIRST)));
    if (fits.length > FIRST) {
        const rest = el("ul", undefined, "near"), d = el("details", undefined, "more");
        rest.append(...rows(fits.slice(FIRST)));
        d.append(el("summary", `and ${fits.length - FIRST} more`), rest);
        more.push(d);
    }
    not.append(...msg.near.map(([name, why]) => row(name, why)));
    sheet.show(title, el("p", `Measured: ${measured}`, "muted"),
        el("h4", msg.fits.length ? `May be (${msg.fits.length})` : "No profile fits these measurements"), fit, ...more,
        ...(msg.near.length ? [el("h4", "Close, but not"), not] : []));
}

function addMessages(items, reset) {
    const box = $("messages");
    if (paused && !reset) { counted(); return; }
    if (reset) box.replaceChildren();
    const follow = reset || box.scrollTop + box.clientHeight >= box.scrollHeight - 4;
    box.append(...items.filter(wanted).map(entry_of));
    while (box.childElementCount > MESSAGES) box.firstElementChild.remove();
    if (follow) box.scrollTop = box.scrollHeight;
    counted();
}

$("message-filter").addEventListener("input", listed_messages);
$("message-failed").addEventListener("change", listed_messages);
$("message-pause").addEventListener("click", () => {
    paused = !paused;
    $("message-pause").textContent = paused ? "▶ Resume" : "❚❚ Pause";
    $("message-pause").setAttribute("aria-pressed", paused);
    if (!paused) listed_messages();
});

$("signals").addEventListener("click", e => {
    const row = e.target.closest("tr");
    if (row) choose(Number(row.dataset.id));
});
$("show").addEventListener("change", () => redraw());
$("signal-filter").addEventListener("input", () => redraw());
$("signal-head").addEventListener("click", e => { // (a column's head: sorted by it, again: the other way, a third time: as before)
    const key = e.target.closest("th")?.dataset.sort;
    if (!key) return;
    sorted = sorted.key !== key ? {key, down: key !== "id" && key !== "what"} : sorted.down === (key !== "id" && key !== "what") ? {key, down: !sorted.down} : {key: null, down: false};
    redraw();
});
const HOLDS = {max: "hold-max", min: "hold-min", boxes: "hold-boxes"}; // as the address names them
for (const id of [...Object.values(HOLDS), "boxes", "span"]) $(id).addEventListener("change", () => redraw());
// a hold begun again from the row now shown: by Clear holds, and when it is ticked anew (the first tick shows what has
// been held all along, as of a run that has ended)
const BEGIN = {max: "peak", min: "mean"};
const begin = name => { if (held && rows.length) held[name] = rows.at(-1)[BEGIN[name]].slice(); };
const used = new Set(); // holds ticked or unticked here
for (const name of Object.keys(BEGIN)) $(HOLDS[name]).addEventListener("change", e => {
    if (e.target.checked && used.has(name)) begin(name);
    used.add(name);
    redraw();
});
$("hold-clear").addEventListener("click", () => {
    Object.keys(BEGIN).forEach(begin);
    for (const s of signals.values()) if (!there(s)) dropped.add(s.id);
    redraw();
});
// a box of your own: drag across the map (its band, and the time down it); it opens in the Workbench as a signal's does
let drawn_box = null, dragging = null, dragged = false; // drawn_box: {low, high, from, to}, Hz from the center and seconds of the run
const drawn_text = () => drawn_box && `${at((drawn_box.low + drawn_box.high) / 2)} ${unit()}, ${freq(drawn_box.high - drawn_box.low)} wide, ${plotting.duration(drawn_box.from)} to ${plotting.duration(drawn_box.to)}`;
function drawn_show() {
    $("drawn").hidden = !drawn_box;
    if (drawn_box) {
        $("drawn").firstElementChild.textContent = `${at((drawn_box.low + drawn_box.high) / 2)} ${unit()}, ${freq(drawn_box.high - drawn_box.low)}`;
        $("drawn").firstElementChild.title = drawn_text(); // (the time too)
    }
    redraw(false);
}
{
    const place = e => {
        const r = $("map").getBoundingClientRect(), [from, to] = times();
        return [offset_at(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width))), to - Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) * (to - from), r];
    };
    $("map").addEventListener("pointerdown", e => {
        if (e.button !== 0 || !monitor.Fs || !monitor.time) return;
        const [f, t, r] = place(e);
        dragging = {f, t, x: e.clientX, y: e.clientY, r};
        dragged = false;
        $("map").setPointerCapture(e.pointerId);
    });
    $("map").addEventListener("pointermove", e => {
        if (!dragging) return;
        if (!dragged && Math.hypot(e.clientX - dragging.x, e.clientY - dragging.y) < 5) return;
        dragged = true;
        const [f, t] = place(e);
        drawn_box = {low: Math.min(f, dragging.f), high: Math.max(f, dragging.f), from: Math.min(t, dragging.t), to: Math.max(t, dragging.t)};
        drawn_show();
    });
    $("map").addEventListener("pointerup", () => { dragging = null; });
    $("drawn-drop").addEventListener("click", () => { drawn_box = null; drawn_show(); });
    $("drawn-open").addEventListener("click", () => {
        if (!drawn_box) return;
        $("note").textContent = "";
        shell.handoff = {text: `a box of ${monitor.folder ?? "the run"}: ${drawn_text()}`, at: Date.now()};
        shell.send({type: "take", region: [drawn_box.low, drawn_box.high, drawn_box.from, drawn_box.to]});
    });
    addEventListener("keydown", e => { if (e.key === "Escape" && drawn_box && !e.target.closest?.("input, select, textarea")) { drawn_box = null; drawn_show(); } });
}
$("map").addEventListener("click", e => {
    if (dragged) { dragged = false; return; } // (the end of a drag: not a click on a signal)
    if (!monitor.Fs || !monitor.time) return;
    const box = e.target.getBoundingClientRect();
    const f = offset_at((e.clientX - box.left) / box.width);
    const [from, to] = times();
    const t = to - (e.clientY - box.top) / box.height * (to - from);
    const slack = (band[1] - band[0]) * monitor.Fs * 4 / box.width, tall = (to - from) * 4 / box.height;
    let best = null;
    for (const span of spans.values()) {
        if (!boxed_as(span)) continue;
        if (t < span.from - tall || t > (span.to ?? to) + tall) continue;
        if (Math.abs(f - span.offset) > span.width / 2 + slack) continue;
        if (!best || span.width < best.width) best = span;
    }
    if (best) choose(best.id);
});
// on the spectrum: the signal there now under the pointer, the narrowest of them
$("spectrum").addEventListener("click", e => {
    const box = e.target.getBoundingClientRect();
    const f = offset_at((e.clientX - box.left) / box.width), slack = (band[1] - band[0]) * monitor.Fs * 4 / box.width;
    const under = boxed().filter(s => Math.abs(f - s.offset) <= s.width / 2 + slack);
    if (under.length) choose(under.reduce((a, b) => b.width < a.width ? b : a).id);
});
// the wheel zooms the band about the pointer (with shift, or sideways: moves along it), a double click shows it all
for (const id of ["spectrum", "map"]) {
    $(id).addEventListener("wheel", e => {
        if (!monitor.Fs) return;
        e.preventDefault();
        const r = e.currentTarget.getBoundingClientRect(), by = e.deltaY || e.deltaX;
        band = e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY) ? plotting.panned(band, Math.sign(by) / 8)
            : plotting.zoomed(band, (e.clientX - r.left) / r.width, by > 0 ? 1.25 : 0.8);
        redraw(false);
    }, {passive: false});
    $(id).addEventListener("dblclick", () => { band = [0, 1]; redraw(false); });
}
const hertz = x => `${at(offset_at(x))} ${unit()}`;
plotting.readout($("spectrum"), x => {
    if (!monitor.Fs || !rows.length) return null;
    const {mean, peak} = rows.at(-1), i = Math.max(0, Math.min(mean.length - 1, Math.floor((offset_at(x) / monitor.Fs + 0.5) * mean.length)));
    return `${hertz(x)}  ${mean[i].toFixed(1)} dB, peak ${peak[i].toFixed(1)} dB`;
});
plotting.readout($("map"), (x, y) => {
    if (!monitor.Fs || !monitor.time) return null;
    const [from, to] = times();
    return `${hertz(x)}  ${plotting.duration(to - y * (to - from))} (${plotting.duration(y * (to - from))} ago)`;
});

// (a canvas is drawn at the size it has: again when that changes, as the table under it fills or the window does)
const sized = new ResizeObserver(() => redraw(false));
for (const id of ["spectrum", "map"]) sized.observe($(id));

const tuned = shell.tuned; // (the one source: the workbench's too)
function start() {
    // (a field left out can only be pointed at while it shows)
    if (shell.kind() === "stream") {
        $("sec-source").open = true;
        if (!$("tune").reportValidity()) return;
    }
    if (blocked()) return;
    $("note").textContent = "";
    shell.send({type: "start", ...form()});
}
$("start-run").addEventListener("click", start);
$("empty-start").addEventListener("click", start);
$("tune").addEventListener("submit", e => { // (Enter in a field)
    if (!shell.is("monitor")) return;
    e.preventDefault();
    if (!going) start();
});
$("pause").addEventListener("click", () => shell.send({type: "pause", on: !run_paused}));
$("restart").addEventListener("click", () => { restarting = true; stopping = true; status(); shell.send({type: "halt"}); });
// a stream kept as a file, for the workbench or a run
const length = $("tune").elements.namedItem("seconds");
try { length.value = JSON.parse(localStorage.getItem("stream-seconds")) ?? ""; } catch { /* nothing kept */ }
length.addEventListener("change", () => localStorage.setItem("stream-seconds", JSON.stringify(length.value)));
function record() {
    if (recording || !$("tune").reportValidity()) return;
    $("note").textContent = "";
    shell.send({type: "record", ...tuned(), seconds: length.value});
}
$("record").addEventListener("click", record);
length.addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); record(); } }); // (not a run)
$("take-capture").addEventListener("click", () => {
    $("note").textContent = "";
    shell.send({type: "take", recording: $("captures").value});
});
shell.hold(() => !!recording); // (the radios are not looked through under one in use)
$("revert").addEventListener("click", () => {
    const now = settings;
    settings = null;
    started(now);
    status();
});
$("run").addEventListener("change", () => { retune(); status(); });
$("run").addEventListener("click", () => setTimeout(status)); // (a radio picked, the source's kind)
document.addEventListener("source-kind", status);
$("file-fs").addEventListener("change", () => {
    const fs = parse_hz($("file-fs").value);
    if (fs > 0) shell.send({type: "source", fs});
    else $("note").textContent = "a sample rate, as 2.4M";
});
$("run-load").addEventListener("click", () => shell.send({type: "run", name: target()}));
$("run-settings").addEventListener("click", async () => {
    const name = target(), of = begun[name];
    if (!of) return;
    if (of.from === "file") { // (the workbench holds one file: what was done to another goes with it)
        if (run_file && run_file !== of.file && !await asking.sure({title: "Replace the Workbench's file?",
            text: `Open ${of.file} in the Workbench, in place of ${run_file}? The steps and boxes made on ${run_file} go with it.`, ok: "Open it"})) return;
        shell.send({type: "reopen", name});
    }
    $("sec-source").open = true;
    fill(of, of.from);
    status();
});
$("run-rename").addEventListener("click", async () => {
    const name = target(), label = await asking.ask({title: "Rename the run", label: "A name for it (empty: the one it had)", value: labels[name] ?? named(name).what, ok: "Rename"});
    if (label !== null) shell.send({type: "rename", name, label});
});
$("run-all").addEventListener("click", () => {
    if ($("run-all").checked) { for (const n of [...runs, ...unread]) if (n !== going) ticked.add(n); }
    else ticked.clear();
    list_runs();
});
$("run-delete").addEventListener("click", async () => {
    const names = [...ticked];
    if (!names.length) return;
    const what = names.length === 1 ? (labels[names[0]] ?? names[0]) : `${names.length} runs`;
    const bytes = names.reduce((n, name) => n + (summaries[name]?.bytes ?? 0), 0);
    if (await asking.sure({title: `Delete ${what}?`, text: `${what}${bytes ? `, ${size_of(bytes)},` : ""} with their messages and samples, will be gone. This cannot be undone.`, ok: "Delete", danger: true})) {
        shell.send({type: "delete", names});
        ticked.clear();
    }
});
$("back-running").addEventListener("click", () => shell.send({type: "run", name: going}));
// what there is of the run shown to keep
$("run-downloads").append(shell.downloader("pcap", "every signal's packets in one capture, an interface each", "run-pcap"),
    shell.downloader("messages", "every signal's messages, a JSON object a line", "run-messages"),
    shell.downloader("signals", "signals.json: what was found", "run-signals"));
$("capture-download").addEventListener("click", () => shell.download("capture", {name: $("captures").value}));

function link() {
    const of = shell.kind(), shown = $("show").value;
    return {query: {run: wantRun ?? (runs.includes(monitor.folder) ? monitor.folder : ""), signal: wantSignal ?? chosen,
        show: shown === "all" ? "" : shown, hold: Object.keys(HOLDS).filter(k => $(HOLDS[k]).checked).join(","),
        boxes: $("boxes").checked ? "" : 0, span: $("span").value === "30" ? "" : $("span").value, source: of === "file" ? "" : of, blind: $("blind").checked ? 1 : "",
        ...of === "capture" ? {recording: wantRecording ?? $("captures").value} : of === "stream" ? tuned.link() : {}}};
}
// the form as the address says it; where the address says nothing of the Monitor, as this browser last had it
const VIEW_KEPT = "monitor-view";
let kept_view = {};
try { kept_view = JSON.parse(localStorage.getItem(VIEW_KEPT)) ?? {}; } catch { /* nothing kept */ }
const said = shell.opened.query.view === "monitor" ? asked : kept_view;
for (const [id, value] of [["show", said.show]]) {
    if (![...$(id).options].some(o => o.value === value)) continue;
    $(id).value = value;
    $(id).dispatchEvent(new Event("change"));
}
if (asked.blind) $("blind").checked = true;
for (const name of (said.hold ?? "").split(",")) if (Object.hasOwn(HOLDS, name)) $(HOLDS[name]).checked = true;
if (said.boxes === "0") $("boxes").checked = false;
if ([...$("span").options].some(o => o.value === said.span)) $("span").value = said.span;
for (const id of [...Object.values(HOLDS), "boxes", "span", "show"]) $(id).addEventListener("change", () => {
    const q = link().query;
    localStorage.setItem(VIEW_KEPT, JSON.stringify({show: q.show, hold: q.hold, boxes: String(q.boxes), span: q.span || "30"}));
});
$("halt").addEventListener("click", () => { restarting = false; stopping = true; status(); shell.send({type: "halt"}); });

shell.view("monitor", {
    near: msg => near_heard(msg),
    handle,
    link,
    reopen() { // (a server begun again shows another folder: the run and signal on the page are asked for)
        if (runs.includes(monitor.folder)) wantRun = monitor.folder;
        if (chosen !== null) { wantSignal = chosen; shell.send({type: "select", id: chosen}); }
    },
    shown: () => redraw(),
});
}
