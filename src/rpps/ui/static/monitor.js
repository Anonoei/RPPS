"use strict";
// The monitor view: a monitor's folder, and the runs that make them. What is shown (names, fields, payloads) came off the air: it goes in as text,
// never as HTML
{

const ROWS = 300;      // rows drawn in the table
const MESSAGES = 300;  // messages kept on the page
const ROWS_HELD = 400; // rows of the spectrum
const SPAN = [20, 70]; // dB the waterfall's colours span, at least and at most
const signals = new Map(); // id -> signal
const spans = new Map();   // n -> span of presence
const heard = new Map();   // id -> its messages as last had: shown at once when it is chosen again
let rows = [];             // the spectrum's, oldest first: {time, mean, peak} (dB, from -Fs/2 up)
let image = null;          // the waterfall of them, a pixel a bin and row; null: to be made
const NOTHING = {folder: "", Fs: null, cf: 0, time: 0, ended: false, written: null};
let monitor = NOTHING;
let chosen = null, pending = false, detailed = ""; // detailed: what the detail shows, drawn again only when it changes

// the folder as it is (state: all of it, anew) and what came since (update)
function folder(msg) {
    if (msg.type === "state") {
        signals.clear();
        spans.clear();
        rows = [];
        image = null;
        if (monitor.folder !== msg.monitor?.folder) { chosen = null; heard.clear(); unchosen(); }
    }
    monitor = msg.monitor ?? NOTHING;
    for (const s of msg.signals) signals.set(s.id, s);
    for (const s of msg.spans) spans.set(s.n, s);
    if (msg.spectrum?.length) {
        rows = [...rows, ...msg.spectrum.map(powers)].slice(-ROWS_HELD);
        image = null;
    }
    redraw();
}

// a row of the spectrum as sent (rpps.analysis.monitor.spectrum) -> its powers [dB]
function powers({time, lo, hi, mean, peak}) {
    const dB = text => Float32Array.from(atob(text), c => lo + c.charCodeAt(0) * (hi - lo) / 255);
    return {time, mean: dB(mean), peak: dB(peak)};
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
    $("no-captures").hidden = !!msg.captures.length;
    $("open-capture").disabled = !msg.captures.length;
    options($("runs"), msg.runs, msg.runs.length ? "choose…" : "none yet");
    $("run-file").textContent = msg.file ?? "no file of samples is open";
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

function redraw() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; header(); table(); spectrum(); map(); detail(); });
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

// the spectrum as it is now: its mean and, faint, its peaks, the signals there now marked under them
function spectrum() {
    const canvas = $("spectrum");
    canvas.hidden = !rows.length || !monitor.Fs;
    if (canvas.hidden) return;
    const [g, w, h, ratio] = cleared(canvas);
    const {mean, peak} = rows.at(-1), foot = h - 16 * ratio;
    const lo = middle(mean) - 8, hi = Math.max(lo + SPAN[0], ...rows.slice(-20).map(r => r.peak.reduce((a, b) => Math.max(a, b)))) + 4;
    const y = v => foot * (hi - v) / (hi - lo), paint = colours();
    for (const s of signals.values()) {
        if (!there(s) || s.offset === null) continue;
        const wide = Math.max(2, s.width / monitor.Fs * w), left = (s.offset / monitor.Fs + 0.5) * w - wide / 2;
        g.fillStyle = paint[kindOf(s)];
        g.globalAlpha = s.id === chosen ? 0.45 : 0.18;
        g.fillRect(left, 0, wide, foot);
        g.globalAlpha = 1;
    }
    g.fillStyle = colour("--text-muted");
    g.strokeStyle = colour("--border-muted");
    for (let v = Math.ceil(lo / 10) * 10; v < hi; v += 10) {
        g.beginPath();
        g.moveTo(0, y(v));
        g.lineTo(w, y(v));
        g.stroke();
        g.fillText(`${v} dB`, 4 * ratio, y(v) - 2);
    }
    for (const [values, alpha] of [[peak, 0.4], [mean, 1]]) {
        // (a column of pixels shows the strongest bin in it)
        const cols = Math.min(w, values.length), top = new Float32Array(cols).fill(-Infinity);
        for (let i = 0; i < values.length; i++) {
            const c = Math.floor(i * cols / values.length);
            top[c] = Math.max(top[c], values[i]);
        }
        g.globalAlpha = alpha;
        g.strokeStyle = colour("--info");
        g.beginPath();
        top.forEach((v, i) => i ? g.lineTo((i + 0.5) * w / cols, y(v)) : g.moveTo(0.5 * w / cols, y(v)));
        g.stroke();
        g.globalAlpha = 1;
    }
    frequencies(g, w, h, ratio);
}

// the waterfall of the rows held, in the colours the latest noise floor and the strongest of them span
function waterfall() {
    const bins = rows.at(-1).peak.length, small = document.createElement("canvas");
    small.width = bins;
    small.height = rows.length;
    const pixels = new ImageData(bins, rows.length);
    const floor = middle(rows.at(-1).peak) - 3;
    const most = rows.reduce((a, r) => r.peak.reduce((b, v) => Math.max(b, v), a), -Infinity);
    const span = Math.min(SPAN[1], Math.max(SPAN[0], most - floor));
    rows.forEach((r, row) => {
        for (let i = 0; i < bins; i++)
            pixels.data.set([...shell.shade(Math.min(255, Math.max(0, 255 * (r.peak[i] - floor) / span))), 255], 4 * (row * bins + i));
    });
    small.getContext("2d").putImageData(pixels, 0, 0);
    return small;
}

// the time the map spans: that of the spectrum's rows where there are any, else the whole run
function times() {
    const from = rows.length ? Math.max(0, rows[0].time - (rows[1] ? rows[1].time - rows[0].time : rows[0].time)) : 0;
    return [from, Math.max(from + 1e-3, monitor.time, rows.at(-1)?.time ?? 0)];
}

function map() {
    const canvas = $("map"), [g, w, h, ratio] = cleared(canvas);
    if (!monitor.Fs || !monitor.time) return;
    const [from, to] = times(), paint = colours();
    const x = f => (f / monitor.Fs + 0.5) * w, y = t => (t - from) / (to - from) * h;
    if (rows.length) {
        image ??= waterfall();
        g.imageSmoothingEnabled = false;
        let top = y(from);
        rows.forEach((r, i) => {
            g.drawImage(image, 0, i, image.width, 1, 0, top, w, Math.max(1, y(r.time) - top));
            top = y(r.time);
        });
    }
    // the unknown first and faint: many fragments of one thing must not hide what is read
    const rank = span => ["", "identified", "received"].indexOf(kindOf(signals.get(span.id)));
    const drawn = [...spans.values()].filter(span => signals.has(span.id) && span.offset !== null && (span.to ?? to) >= from);
    for (const span of drawn.sort((a, b) => rank(a) - rank(b))) {
        const kind = kindOf(signals.get(span.id));
        const wide = Math.max(2, span.width / monitor.Fs * w), top = y(Math.max(from, span.from));
        const box = [x(span.offset) - wide / 2, top, wide, Math.max(2, y(span.to ?? to) - top)];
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
$("show").addEventListener("change", redraw);
$("map").addEventListener("click", e => {
    if (!monitor.Fs || !monitor.time) return;
    const box = e.target.getBoundingClientRect();
    const f = ((e.clientX - box.left) / box.width - 0.5) * monitor.Fs;
    const [from, to] = times();
    const t = from + (e.clientY - box.top) / box.height * (to - from);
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
    const under = [...signals.values()].filter(s => there(s) && s.offset !== null && Math.abs(f - s.offset) <= s.width / 2 + slack);
    if (under.length) choose(under.reduce((a, b) => b.width < a.width ? b : a).id);
});
window.addEventListener("resize", redraw);

const tuned = shell.stream($("run-stream"), {rate: true});
$("of").addEventListener("change", () => {
    for (const part of $("run").querySelectorAll("[data-of]")) {
        part.hidden = part.dataset.of !== $("of").value;
        if (part.tagName === "FIELDSET") part.disabled = part.hidden; // (not checked while another is chosen)
    }
});
$("run").addEventListener("submit", e => {
    e.preventDefault();
    $("note").textContent = "";
    const of = $("of").value;
    const what = {stream: tuned, capture: () => ({name: $("run-capture").value}), file: () => ({})}[of]();
    shell.send({type: "start", from: of, blind: $("blind").checked, ...what});
});
$("halt").addEventListener("click", () => shell.send({type: "halt"}));
$("runs").addEventListener("change", () => {
    if ($("runs").value) shell.send({type: "run", name: $("runs").value});
});

shell.view("monitor", {
    handle,
    reopen() { if (chosen !== null) shell.send({type: "select", id: chosen}); },
    shown: redraw,
});
}
