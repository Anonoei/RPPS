"use strict";
// The monitor view: a monitor's folder, and the runs that make them. What is shown (names, fields, payloads) came off the air: it goes in as text,
// never as HTML
{

const ROWS = 300;      // rows drawn in the table
const MESSAGES = 300;  // messages kept on the page
const ROWS_HELD = 600; // rows of the spectrum
const TICKS = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600, 7200]; // seconds between the map's times
const SLOW = 500;      // ms between the table's redraws while a run goes: the spectrum is drawn as it comes
const SPAN = [20, 45]; // dB the waterfall's colours span, at least and at most (stronger is all one colour)
const signals = new Map(); // id -> signal
const spans = new Map();   // n -> span of presence
const heard = new Map();   // id -> its messages as last had: shown at once when it is chosen again
let rows = [];             // the spectrum's, oldest first: {time, mean, peak} (dB, from -Fs/2 up)
const image = document.createElement("canvas"); // their waterfall, a pixel a bin and row, the newest at the bottom
let drawn = null;          // what it was coloured with {floor, span}; null: to be made
let fresh = 0;             // rows not yet in it
let held = null;           // {max, min} of the spectrum since each was last begun
const dropped = new Set(); // ids of signals gone whose held boxes were cleared
const NOTHING = {folder: "", Fs: null, cf: 0, time: 0, ended: false, written: null};
let monitor = NOTHING;
let chosen = null, pending = false, slow = null, listed = 0, detailed = ""; // detailed: what the detail shows, drawn again only when it changes
let runs = []; // the runs of the work folder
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
        if (monitor.folder !== msg.monitor?.folder) { chosen = null; heard.clear(); unchosen(); }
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
    $("detail").textContent = "Choose a signal on the map or in the table.";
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

// the recordings and runs there are, and the run going
function work(msg) {
    options($("captures"), msg.captures);
    options($("run-capture"), msg.captures);
    document.dispatchEvent(new Event("captures")); // (the workbench's too: what it offers back may be one)
    $("no-captures").hidden = !!msg.captures.length;
    $("open-capture").disabled = !msg.captures.length;
    options($("runs"), msg.runs, msg.runs.length ? "choose…" : "none yet");
    runs = msg.runs;
    if (wantRecording !== null && msg.captures.includes(wantRecording)) {
        $("run-capture").value = wantRecording;
        wantRecording = null;
    }
    if (wantRun !== null && monitor.folder !== wantRun) {
        if (runs.includes(wantRun)) shell.send({type: "run", name: wantRun});
        else { $("note").textContent = `no run ${wantRun} here`; wantRun = wantSignal = null; }
    } else wantRun = null;
    $("run-file").textContent = msg.file ?? "no file of samples is open";
    chosen_source();
    $("start-run").disabled = !!msg.running;
    $("halt").disabled = !msg.running;
    const said = msg.log.length > 0;
    $("log").hidden = !said;
    if (!said) return;
    $("log").querySelector("summary").textContent = msg.running ? `running: ${msg.log.at(-1)}` :
        `ended${msg.code ? ` (${msg.code})` : ""}: ${msg.log.at(-1)}`;
    $("log").querySelector("pre").textContent = msg.log.join("\n");
}

const HEARD = {
    state: folder,
    update: folder,
    work,
    messages: msg => {
        heard.set(msg.id, [...msg.reset ? [] : heard.get(msg.id) ?? [], ...msg.items].slice(-MESSAGES));
        if (msg.id === chosen) addMessages(msg.items, msg.reset);
    },
    error: msg => { $("note").textContent = msg.text; },
};
const handle = msg => HEARD[msg.type]?.(msg);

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
const kindOf = s => received(s) ? "received" : s.profile ? "identified" : "";
const there = s => s.present && !monitor.ended;
const mhz = s => s.offset === null ? "?" : ((monitor.cf + s.offset) / 1e6).toFixed(4);

function what(s) {
    if (s.profile) return s.state && s.state !== "locked" ? `${s.profile} (${s.state})` : s.profile;
    return s.unsolved ? `unknown: ${s.unsolved}` : "";
}

function header() {
    if (!shell.is("monitor")) return;
    $("folder").textContent = monitor.folder || "no run shown";
    $("source").textContent = monitor.Fs ? `${(monitor.cf / 1e6).toFixed(3)} MHz, ${(monitor.Fs / 1e6).toFixed(3)} MS/s` : "";
    $("clock").textContent = monitor.folder ? `${monitor.time.toFixed(0)} s` + (monitor.ended ? ", ended" : "") : "";
    let now = 0, got = 0;
    for (const s of signals.values()) { now += there(s); got += received(s); }
    $("counts").textContent = `${signals.size} signals, ${now} there now, ${got} received`;
}

function table() {
    const show = $("show").value;
    const list = [...signals.values()].filter(s => show === "all" || (show === "present" ? there(s) : received(s)));
    list.sort((a, b) => received(b) - received(a) || b.good - a.good || !!b.profile - !!a.profile ||
        b.present - a.present || (b.snr ?? -999) - (a.snr ?? -999) || a.id - b.id);
    $("shown").textContent = list.length > ROWS ? `the first ${ROWS} of ${list.length}` : `${list.length}`;
    $("signals").replaceChildren(...list.slice(0, ROWS).map(s => {
        const row = document.createElement("tr");
        row.dataset.id = s.id;
        row.className = `${there(s) || monitor.ended ? "" : "gone"} ${s.id === chosen ? "chosen" : ""}`;
        const cells = [mhz(s), s.width === null ? "" : (s.width / 1e3).toFixed(1), s.snr === null ? "" : s.snr.toFixed(0),
            what(s), s.messages || "", s.failed || ""];
        cells.forEach((text, i) => {
            const cell = document.createElement("td");
            cell.textContent = text;
            if (i === 3) cell.className = kindOf(s);
            row.append(cell);
        });
        return row;
    }));
}

const colour = name => getComputedStyle(document.body).getPropertyValue(name);
const colours = () => ({received: colour("--success"), identified: colour("--info"), "": colour("--highlight")});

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

// the frequencies across, along the bottom
function frequencies(g, w, h, ratio) {
    g.fillStyle = colour("--text-muted");
    for (let i = 0; i <= 4; i++) {
        g.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
        g.fillText(((monitor.cf + (i / 4 - 0.5) * monitor.Fs) / 1e6).toFixed(2), i / 4 * w, h - 3 * ratio);
    }
    g.textAlign = "left";
}

const middle = values => Float32Array.from(values).sort()[values.length >> 1];

const boxed = () => [...signals.values()].filter(s => {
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
    const y = v => foot * (hi - v) / (hi - lo), paint = colours();
    g.fillStyle = colour("--text-muted");
    g.strokeStyle = colour("--border-muted");
    const step = [10, 20, 50, 100].find(d => (hi - lo) / d <= 6) ?? 200; // (as many lines as can be read)
    for (let v = Math.ceil(lo / step) * step; v < hi; v += step) {
        g.beginPath();
        g.moveTo(0, y(v));
        g.lineTo(w, y(v));
        g.stroke();
        g.fillText(`${v} dB`, 4 * ratio, y(v) - 2);
    }
    const lines = [[peak, 0.35, "--info"], [mean, 1, "--info"], [most, 0.9, "--warning"], [least, 0.9, "--success"]];
    for (const [values, alpha, name] of lines) {
        if (!values) continue;
        // (a column of pixels shows the strongest bin in it)
        const cols = Math.min(w, values.length), top = new Float32Array(cols).fill(-Infinity);
        for (let i = 0; i < values.length; i++) {
            const c = Math.floor(i * cols / values.length);
            top[c] = Math.max(top[c], values[i]);
        }
        g.globalAlpha = alpha;
        g.strokeStyle = colour(name);
        g.beginPath();
        top.forEach((v, i) => i ? g.lineTo((i + 0.5) * w / cols, y(v)) : g.moveTo(0.5 * w / cols, y(v)));
        g.stroke();
        g.globalAlpha = 1;
    }
    if ($("boxes").checked) boxes(g, w, foot, ratio, y, paint);
    frequencies(g, w, h, ratio);
}

// each signal from just over its strongest down to the foot, numbered where there is room
function boxes(g, w, foot, ratio, y, paint) {
    const {mean} = rows.at(-1), bins = mean.length;
    const bin = f => Math.max(0, Math.min(bins - 1, Math.floor((f / monitor.Fs + 0.5) * bins)));
    let free = [0, 0]; // where the last number of each of two lines ended
    for (const s of boxed().sort((a, b) => a.offset - b.offset)) {
        const wide = Math.max(2, s.width / monitor.Fs * w), left = (s.offset / monitor.Fs + 0.5) * w - wide / 2;
        const strongest = (there(s) ? mean : held.max).subarray(bin(s.offset - s.width / 2), bin(s.offset + s.width / 2) + 1).reduce((a, b) => Math.max(a, b));
        const top = Math.max(1, Math.min(foot - 8 * ratio, y(strongest) - 6 * ratio));
        g.strokeStyle = g.fillStyle = s.id === chosen ? colour("--text") : paint[kindOf(s)];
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

const SHADES = Uint32Array.from({length: 256}, (_, v) => { // (the colours as an image's pixels, little end first)
    const [r, gr, b] = shell.shade(v);
    return (255 << 24 | b << 16 | gr << 8 | r) >>> 0;
});

// the waterfall brought up to the rows held: the new ones added at its foot, all coloured again only when the noise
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
    const to = Math.max(first + 1e-3, monitor.time, rows.at(-1)?.time ?? 0);
    const from = rows.length ? Math.max(first, to - Number($("span").value)) : 0;
    return [from, to];
}

// how long ago, down the left, and how much is shown, at the foot
function ages(g, h, ratio, from, to) {
    const step = TICKS.find(s => (to - from) / s <= 6) ?? TICKS.at(-1);
    const said = (text, y) => {
        g.fillStyle = colour("--bg-dark");
        g.globalAlpha = 0.7;
        g.fillRect(0, y - 11 * ratio, g.measureText(text).width + 8 * ratio, 14 * ratio);
        g.globalAlpha = 1;
        g.fillStyle = colour("--text");
        g.fillText(text, 4 * ratio, y);
    };
    const length = to - from;
    said(`${length < 10 ? length.toFixed(1) : Math.round(length)} s shown`, h - 4 * ratio);
    for (let ago = step; ago < length; ago += step) {
        const y = h * ago / length;
        if (y > h - 20 * ratio) break;
        g.fillStyle = colour("--text");
        g.fillRect(0, y, 6 * ratio, ratio);
        said(`-${ago} s`, y - 2 * ratio);
    }
}

function map() {
    const canvas = $("map"), [g, w, h, ratio] = cleared(canvas);
    if (!monitor.Fs || !monitor.time) return;
    const [from, to] = times(), paint = colours();
    const x = f => (f / monitor.Fs + 0.5) * w, y = t => (to - t) / (to - from) * h; // (the newest at the top)
    if (rows.length) {
        waterfall();
        g.imageSmoothingEnabled = false;
        g.globalCompositeOperation = "lighten"; // (several rows to a pixel: the brightest shows, a short burst with it)
        let before = from; // (a row is of the time since the one before it: drawn above that one)
        rows.forEach((r, i) => {
            if (r.time <= from) return; // (rolled off)
            g.drawImage(image, 0, ROWS_HELD - rows.length + i, image.width, 1, 0, y(r.time), w, Math.max(1, y(before) - y(r.time)));
            before = r.time;
        });
        g.globalCompositeOperation = "source-over";
    }
    // the unknown first and faint: many fragments of one thing must not hide what is read
    const rank = span => ["", "identified", "received"].indexOf(kindOf(signals.get(span.id)));
    const drawn = [...spans.values()].filter(span => signals.has(span.id) && span.offset !== null && (span.to ?? to) >= from);
    for (const span of drawn.sort((a, b) => rank(a) - rank(b))) {
        const kind = kindOf(signals.get(span.id));
        const wide = Math.max(2, span.width / monitor.Fs * w), top = y(span.to ?? to);
        const box = [x(span.offset) - wide / 2, top, wide, Math.max(2, y(Math.max(from, span.from)) - top)];
        g.globalAlpha = kind ? 1 : rows.length ? 0.7 : 0.35;
        g.fillStyle = g.strokeStyle = span.id === chosen ? colour("--text") : paint[kind];
        g.lineWidth = (span.id === chosen ? 2 : 1) * ratio;
        if (rows.length) g.strokeRect(...box); // (over the waterfall: round the signal, which shows)
        else {
            g.fillStyle = paint[kind];
            g.fillRect(...box);
            if (span.id === chosen) g.strokeRect(...box);
        }
    }
    g.globalAlpha = 1;
    g.lineWidth = 1;
    ages(g, h, ratio, from, to);
    if (!rows.length) frequencies(g, w, h, ratio); // (else the spectrum above says them)
}

function detail() {
    const s = chosen === null ? null : signals.get(chosen);
    const box = $("detail");
    if (!s) return;
    const title = document.createElement("h3");
    title.textContent = `${mhz(s)} MHz  ${s.profile ?? "unknown"}`;
    const lines = [
        `signal ${s.id}, ${there(s) ? "there now" : "gone"}` + (s.state ? `, ${s.state}` : "") + (s.why ? `: ${s.why}` : ""),
        [s.width !== null && `${(s.width / 1e3).toFixed(1)} kHz wide`, s.snr !== null && `SNR ${s.snr.toFixed(1)} dB`,
            s.baud && `${(s.baud / 1e3).toFixed(1)} kBd`, s.duty !== null && `${(s.duty * 100).toFixed(1)}% on`].filter(Boolean).join(", "),
        received(s) ? `${s.messages} messages, ${s.good} good, ${s.failed} failed, ${s.bits} bits` + (s.dropped ? `, ${s.dropped} samples dropped` : "") : "",
        !s.profile && s.unsolved ? `not identified: ${s.unsolved}` : "",
        s.capture ? "" : "no samples of it are kept (yet): nothing to open in the workbench",
    ];
    const now = JSON.stringify([title.textContent, lines, s.capture]);
    if (now === detailed) return; // (a button drawn again while pressed would miss its click)
    detailed = now;
    box.className = "";
    box.replaceChildren(title, ...lines.filter(Boolean).map(text => {
        const line = document.createElement("div");
        line.textContent = text;
        return line;
    }));
    if (!s.capture) return;
    const take = document.createElement("button");
    take.type = "button";
    take.textContent = "Open in workbench";
    take.title = "take this signal's samples apart";
    take.addEventListener("click", () => { $("note").textContent = ""; shell.send({type: "take", id: s.id}); });
    box.append(take);
}

function choose(id) {
    chosen = id;
    $("messages").replaceChildren();
    if (heard.has(id)) addMessages(heard.get(id), true);
    else if (!shell.online()) $("messages").replaceChildren(Object.assign(document.createElement("div"),
        {className: "muted", textContent: "its messages were not looked at before the server went"}));
    shell.send({type: "select", id});
    redraw();
}

function brief(fields) {
    const all = fields || {};
    return Object.entries(all).filter(([k, v]) => typeof v !== "object" && !(`${k}.name` in all))
        .map(([k, v]) => `${k.replace(/\.name$/, "")}=${v}`).join(" ");
}

function addMessages(items, reset) {
    const box = $("messages");
    if (reset) box.replaceChildren();
    const follow = reset || box.scrollTop + box.clientHeight >= box.scrollHeight - 4;
    for (const m of items) {
        const entry = document.createElement("details"), head = document.createElement("summary");
        if (m.crc_ok === false) entry.className = "bad";
        head.textContent = `${typeof m.time === "number" ? m.time.toFixed(3) : ""}  ${m.kind ?? ""}  ` +
            `${brief(m.fields) || m.payload || ""}`;
        entry.append(head);
        entry.addEventListener("toggle", () => {
            if (!entry.open || entry.childElementCount > 1) return;
            const body = document.createElement("pre");
            body.textContent = JSON.stringify(m, null, 2);
            entry.append(body);
        });
        box.append(entry);
    }
    while (box.childElementCount > MESSAGES) box.firstElementChild.remove();
    if (follow) box.scrollTop = box.scrollHeight;
}

$("signals").addEventListener("click", e => {
    const row = e.target.closest("tr");
    if (row) choose(Number(row.dataset.id));
});
$("show").addEventListener("change", () => redraw());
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
$("map").addEventListener("click", e => {
    if (!monitor.Fs || !monitor.time) return;
    const box = e.target.getBoundingClientRect();
    const f = ((e.clientX - box.left) / box.width - 0.5) * monitor.Fs;
    const [from, to] = times();
    const t = to - (e.clientY - box.top) / box.height * (to - from);
    const slack = monitor.Fs * 4 / box.width, tall = (to - from) * 4 / box.height;
    let best = null;
    for (const span of spans.values()) {
        if (t < span.from - tall || t > (span.to ?? to) + tall) continue;
        if (Math.abs(f - span.offset) > span.width / 2 + slack) continue;
        if (!best || span.width < best.width) best = span;
    }
    if (best) choose(best.id);
});
// on the spectrum: the signal there now under the pointer, the narrowest of them
$("spectrum").addEventListener("click", e => {
    const box = e.target.getBoundingClientRect();
    const f = ((e.clientX - box.left) / box.width - 0.5) * monitor.Fs, slack = monitor.Fs * 4 / box.width;
    const under = boxed().filter(s => Math.abs(f - s.offset) <= s.width / 2 + slack);
    if (under.length) choose(under.reduce((a, b) => b.width < a.width ? b : a).id);
});
// (a canvas is drawn at the size it has: again when that changes, as the table under it fills or the window does)
const sized = new ResizeObserver(() => redraw(false));
for (const id of ["spectrum", "map"]) sized.observe($(id));

const tuned = shell.stream($("run-stream"), {rate: true, view: "monitor"});
$("of").addEventListener("change", () => {
    for (const part of $("run").querySelectorAll("[data-of]")) {
        part.hidden = part.dataset.of !== $("of").value;
        if (part.tagName === "FIELDSET") part.disabled = part.hidden; // (not checked while another is chosen)
    }
});
// the source and runs, shown or folded away to the line above them, which then says what Start would run
function fold(away) {
    $("setup").hidden = away;
    $("fold").setAttribute("aria-expanded", !away);
    $("fold").textContent = `${away ? "▸" : "▾"} Source`;
    localStorage.setItem("monitor-folded", away ? "1" : "");
    chosen_source();
}
const SOURCE = {
    stream: () => { const s = tuned.link(); return [s.device ?? s.via, s.cf, s.rate && `${s.rate}S/s`, s.gain].filter(Boolean).join(" · ") || "no stream named"; },
    capture: () => $("run-capture").value || "no recording",
    file: () => $("run-file").textContent,
};
const chosen_source = () => { $("folded").textContent = $("setup").hidden ? SOURCE[$("of").value]() : ""; };
$("fold").addEventListener("click", () => fold(!$("setup").hidden));
$("run").addEventListener("change", chosen_source);
// (a field left out can only be pointed at while it shows)
$("start-run").addEventListener("click", () => { if (!$("run").checkValidity()) fold(false); });
$("run").addEventListener("submit", e => {
    e.preventDefault();
    $("note").textContent = "";
    const of = $("of").value;
    const what = {stream: tuned, capture: () => ({name: $("run-capture").value}), file: () => ({})}[of]();
    shell.send({type: "start", from: of, blind: $("blind").checked, ...what});
});
function link() {
    const of = $("of").value, shown = $("show").value;
    return {query: {run: wantRun ?? (runs.includes(monitor.folder) ? monitor.folder : ""), signal: wantSignal ?? chosen,
        show: shown === "all" ? "" : shown, hold: Object.keys(HOLDS).filter(k => $(HOLDS[k]).checked).join(","),
        boxes: $("boxes").checked ? "" : 0, span: $("span").value === "30" ? "" : $("span").value, source: $("setup").hidden ? 0 : "", of: of === "stream" ? "" : of, blind: $("blind").checked ? 1 : "",
        ...of === "capture" ? {recording: wantRecording ?? $("run-capture").value} : of === "stream" ? tuned.link() : {}}};
}
// the form as the address says it
for (const [id, value] of [["of", asked.of], ["show", asked.show]]) {
    if (![...$(id).options].some(o => o.value === value)) continue;
    $(id).value = value;
    $(id).dispatchEvent(new Event("change"));
}
if (asked.blind) $("blind").checked = true;
for (const name of (asked.hold ?? "").split(",")) if (Object.hasOwn(HOLDS, name)) $(HOLDS[name]).checked = true;
if (asked.boxes === "0") $("boxes").checked = false;
if ([...$("span").options].some(o => o.value === asked.span)) $("span").value = asked.span;
fold(asked.source === "0" || asked.source === undefined && !!localStorage.getItem("monitor-folded"));
$("halt").addEventListener("click", () => shell.send({type: "halt"}));
$("runs").addEventListener("change", () => {
    if ($("runs").value) shell.send({type: "run", name: $("runs").value});
});

shell.view("monitor", {
    handle,
    link,
    reopen() { // (a server begun again shows another folder: the run and signal on the page are asked for)
        if (runs.includes(monitor.folder)) wantRun = monitor.folder;
        if (chosen !== null) { wantSignal = chosen; shell.send({type: "select", id: chosen}); }
    },
    shown: () => redraw(),
});
}
