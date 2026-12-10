"use strict";
// The monitor view: a monitor's folder, and the runs that make them. What is shown (names, fields, payloads) came off the air: it goes in as text,
// never as HTML
{

const ROWS = 300;      // rows drawn in the table
const MESSAGES = 300;  // messages kept on the page
const signals = new Map(); // id -> signal
const spans = new Map();   // n -> span of presence
const NOTHING = {folder: "", Fs: null, cf: 0, time: 0, ended: false, written: null};
let monitor = NOTHING;
let chosen = null, pending = false, detailed = ""; // detailed: what the detail shows, drawn again only when it changes

// the folder as it is (state: all of it, anew) and what came since (update)
function folder(msg) {
    if (msg.type === "state") {
        signals.clear();
        spans.clear();
        if (monitor.folder !== msg.monitor?.folder) { chosen = null; unchosen(); }
    }
    monitor = msg.monitor ?? NOTHING;
    for (const s of msg.signals) signals.set(s.id, s);
    for (const s of msg.spans) spans.set(s.n, s);
    redraw();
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
    messages: msg => { if (msg.id === chosen) addMessages(msg.items, msg.reset); },
    error: msg => { $("note").textContent = msg.text; },
};
const handle = msg => HEARD[msg.type]?.(msg);

function redraw() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; header(); table(); map(); detail(); });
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

function map() {
    const canvas = $("map"), ratio = window.devicePixelRatio || 1;
    const w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const g = canvas.getContext("2d");
    g.clearRect(0, 0, w, h);
    if (!monitor.Fs || !monitor.time) return;
    const colour = name => getComputedStyle(document.body).getPropertyValue(name);
    const colours = {received: colour("--success"), identified: colour("--info"), "": colour("--highlight")};
    const x = f => (f / monitor.Fs + 0.5) * w, y = t => t / monitor.time * h;
    // the unknown first and faint: many fragments of one thing must not hide what is read
    const rank = span => ["", "identified", "received"].indexOf(kindOf(signals.get(span.id)));
    const drawn = [...spans.values()].filter(span => signals.has(span.id) && span.offset !== null);
    for (const span of drawn.sort((a, b) => rank(a) - rank(b))) {
        const s = signals.get(span.id);
        g.fillStyle = colours[kindOf(s)];
        g.globalAlpha = kindOf(s) ? 1 : 0.35;
        const wide = Math.max(2, span.width / monitor.Fs * w), top = y(span.from);
        g.fillRect(x(span.offset) - wide / 2, top, wide, Math.max(2, y(span.to ?? monitor.time) - top));
        g.globalAlpha = 1;
        if (span.id === chosen) {
            g.strokeStyle = colour("--text");
            g.strokeRect(x(span.offset) - wide / 2, top, wide, Math.max(2, y(span.to ?? monitor.time) - top));
        }
    }
    g.fillStyle = colour("--text-muted");
    g.font = `${11 * ratio}px Arial`;
    for (let i = 0; i <= 4; i++) {
        g.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
        g.fillText(((monitor.cf + (i / 4 - 0.5) * monitor.Fs) / 1e6).toFixed(2), i / 4 * w, h - 3 * ratio);
    }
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
    const t = (e.clientY - box.top) / box.height * monitor.time;
    const slack = monitor.Fs * 4 / box.width, tall = monitor.time * 4 / box.height;
    let best = null;
    for (const span of spans.values()) {
        if (t < span.from - tall || t > (span.to ?? monitor.time) + tall) continue;
        if (Math.abs(f - span.offset) > span.width / 2 + slack) continue;
        if (!best || span.width < best.width) best = span;
    }
    if (best) choose(best.id);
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
