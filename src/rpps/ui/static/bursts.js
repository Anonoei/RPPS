"use strict";
// The bursts of the workbench's file (a part of the workbench page: workbench.js): every burst on time against
// frequency, their systems, and one system's bursts folded on its frame

{
const COLORS = [210, 45, 140, 0, 280, 180, 320, 90]; // hues, a system each, around again
const themed = name => getComputedStyle(document.documentElement).getPropertyValue(name); // (a canvas is told its colors: theme.css's)
const color = (k, light = 62) => k < 0 ? themed("--highlight") : `hsl(${COLORS[k % COLORS.length]} 55% ${light}%)`;
const LEFT = 62, BOTTOM = 16; // pixels of the axes

let file = null, found = null, chosen = null, busy = null, refused = null; // the last thing the server would not do
const plans = new Map(), trials = new Map(); // system -> what the server said
let view = null; // [t0, t1, f0, f1] of the map: seconds, Hz from the center

const make = (tag, text, cls) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    if (cls) e.className = cls;
    return e;
};
const hz = f => Math.abs(f) >= 1e6 ? `${Number((f / 1e6).toFixed(4))} MHz` : `${Number((f / 1e3).toFixed(2))} kHz`;
const sec = t => Math.abs(t) >= 1 ? `${Number(t.toFixed(3))} s` : `${Number((t * 1e3).toFixed(3))} ms`;
const whole = () => { view = found ? [0, found.seconds, -found.Fs / 2, found.Fs / 2] : null; };

function sized(canvas) {
    const box = canvas.parentElement;
    canvas.width = box.clientWidth;
    canvas.height = box.clientHeight;
    const g = canvas.getContext("2d");
    g.font = "11px monospace";
    return [g, canvas.width, canvas.height];
}

// steps of a round size across lo..hi, about `n` of them
function ticks(lo, hi, n) {
    const rough = (hi - lo) / n, ten = 10 ** Math.floor(Math.log10(rough));
    const step = ten * [1, 2, 5, 10].find(m => m * ten >= rough);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) out.push(v);
    return out;
}

function map() {
    const [g, w, h] = sized($("burst-map"));
    if (!found || !w) return;
    const [t0, t1, f0, f1] = view;
    const x = t => LEFT + (t - t0) / (t1 - t0) * (w - LEFT), y = f => (f1 - f) / (f1 - f0) * (h - BOTTOM);
    g.save();
    g.beginPath();
    g.rect(LEFT, 0, w - LEFT, h - BOTTOM);
    g.clip();
    for (const [a, b, f, width, , k, artifact] of found.bursts) {
        if (b < t0 || a > t1 || f + width / 2 < f0 || f - width / 2 > f1) continue;
        g.fillStyle = color(artifact ? -1 : k);
        g.globalAlpha = chosen === null || k === chosen ? 1 : 0.25;
        g.fillRect(x(a), y(f + width / 2), Math.max(1, x(b) - x(a)), Math.max(1, y(f - width / 2) - y(f + width / 2)));
    }
    g.restore();
    g.globalAlpha = 1;
    g.fillStyle = themed("--text-muted");
    for (const f of ticks(f0, f1, 6)) g.fillText(hz(f + found.cf), 2, Math.max(10, y(f) + 4)); // (the top one within the canvas)
    for (const t of ticks(t0, t1, 8)) g.fillText(sec(t), x(t), h - 3);
}

function fold() {
    const [g, w, h] = sized($("burst-fold"));
    const system = found?.groups[chosen], period = Number($("fold-ms").value) / 1e3;
    if (!system || !w || !(period > 0)) return;
    const plan = plans.get(chosen), origin = plan ? plan.origin : 0;
    const channels = system.channels.map(f => f - found.cf), rows = channels.length;
    const row = f => channels.reduce((best, c, i) => Math.abs(c - f) < Math.abs(channels[best] - f) ? i : best, 0);
    const x = t => LEFT + t / period * (w - LEFT), high = (h - BOTTOM) / rows, y = i => (rows - 1 - i) * high;
    const phase = t => ((t - origin) % period + period) % period;
    g.fillStyle = color(chosen);
    g.globalAlpha = 0.45;
    for (const [a, b, f, , , k] of found.bursts) {
        if (k !== chosen) continue;
        const at = phase(a), top = y(row(f)) + 1, tall = Math.max(1, high - 2);
        g.fillRect(x(at), top, Math.max(1, x(at + b - a) - x(at)), tall);
        if (at + b - a > period) g.fillRect(x(0), top, x(at + b - a - period) - x(0), tall); // (over the end: from the start)
    }
    g.globalAlpha = 1;
    if (plan && Math.abs(plan.frame - period) < 1e-6 * period) {
        g.strokeStyle = themed("--text");
        for (const s of plan.slots) g.strokeRect(x(s.start) + 0.5, y(row(s.freq)) + 0.5, x(s.start + s.length) - x(s.start), high - 1);
    }
    g.fillStyle = themed("--text-muted");
    const every = Math.max(1, Math.ceil(rows / ((h - BOTTOM) / 12)));
    for (let i = 0; i < rows; i += every) g.fillText(hz(system.channels[i]), 2, y(i) + high / 2 + 4);
    for (const t of ticks(0, period, 8)) g.fillText(sec(t), x(t), h - 3);
}

function side() {
    $("bursts-find").disabled = !file || !!busy;
    $("bursts-said").textContent = busy ?? refused ?? (!file || !found ? "" : !found.total && !found.groups.length ? `no bursts in ${sec(found.seconds)} of ${file}` :
        !found.total && found.groups.every(g => g.hand) ? `systems set up by hand, of ${file}` :
        `${found.total} bursts in ${sec(found.seconds)} of ${file}${found.seconds < 0.999 * found.length ? ` (of ${sec(found.length)})` : ""}` +
        `${found.total > found.bursts.length ? `, the ${found.bursts.length} biggest drawn` : ""}`);
    $("systems-part").hidden = !found?.groups.length;
    $("systems").replaceChildren(...(found?.groups ?? []).map((s, k) => {
        const row = make("li", undefined, k === chosen ? "chosen" : ""), swatch = make("span", undefined, "swatch");
        swatch.style.background = color(k);
        const what = make("span", `${s.bursts} bursts, ${s.channels.length > 1 ? `${s.channels.length} channels ${hz(s.spacing)} apart` : hz(s.channels[0])}` +
            `, ${hz(s.width)} wide${s.lengths.length ? `, ${s.lengths.slice(0, 2).map(([t]) => sec(t)).join(" and ")} long` : ""}`, "what");
        what.title = s.text;
        const act = (text, title, type) => {
            const b = make("button", text);
            b.type = "button";
            b.title = title;
            b.addEventListener("click", e => { e.stopPropagation(); choose(k); shell.send({type, group: k}); });
            return b;
        };
        row.append(make("b", String(k + 1)), swatch, what,
            act("Time plan", "its unit, frame and slots, from when its bursts come", "bursts_plan"),
            act("What is it?", "demodulate some of its bursts and try the shipped profiles", "bursts_try"),
            act("Demodulate", "its receive steps in place of the chain's: every burst of the system cut out, then the steps you add or a search finds", "bursts_demod"));
        row.addEventListener("click", () => choose(k === chosen ? null : k));
        return row;
    }));
    const system = found?.groups[chosen];
    $("system").hidden = !system;
    if (!system) return;
    $("system-text").textContent = system.text;
    $("system-trial").textContent = trials.get(chosen) ?? "";
    $("channels").tBodies[0].replaceChildren(...system.channels.map((f, i) => {
        const row = make("tr");
        row.append(make("td", String(i)), make("td", (f / 1e6).toFixed(4)), make("td", String(system.counts[i])));
        return row;
    }));
}

function planned() {
    const plan = plans.get(chosen);
    $("plan-save").hidden = !plan;
    $("plan-text").textContent = plan ? `unit ${sec(plan.btu)}, frame ${sec(plan.frame)}, ${plan.slots.length} slots: ${plan.text}` : "";
    $("plan-slots").textContent = plan && found.groups[chosen].channels.length > 1 ? `channels in the frame's time order: ${plan.channels.join(" ")}` : "";
}

function redraw() {
    side();
    planned();
    map();
    fold();
}

function choose(k) {
    chosen = k;
    const system = found?.groups[k], plan = plans.get(k);
    $("fold-ms").value = plan ? Number((plan.frame * 1e3).toPrecision(9)) : system?.period ? Number((system.period * 1e3).toPrecision(4)) : "";
    $("plan-name").value = "";
    redraw();
}

const SAID = {
    state(msg) {
        const same = file === msg.file && found && msg.found && found.total === msg.found.total;
        file = msg.file;
        found = msg.found;
        busy = msg.busy;
        if (!same) {
            plans.clear();
            trials.clear();
            whole();
            choose(found?.groups.length ? 0 : null);
        } else redraw();
    },
    busy(msg) { busy = `${msg.what}…`; refused = null; $("hand-said").textContent = busy; side(); },
    idle() { busy = null; side(); },
    plan(msg) { plans.set(msg.group, msg); $("bursts-top").open = $("folding").open = true; choose(msg.group); },
    trial(msg) { trials.set(msg.group, msg.text); side(); },
    measured(msg) { // (what the box's bursts say: the form of "Add signal…" filled in, to be changed)
        const mhz = msg.cf !== 0, ms = v => Number((v * 1e3).toPrecision(4));
        const set = (id, v) => { $(id).value = v; };
        set("hand-center", Number((msg.center / (mhz ? 1e6 : 1e3)).toPrecision(9)));
        const by = msg.width >= 2e6 ? 1e6 : msg.width < 2e3 ? 1 : 1e3; // (the unit of the width and spacing: what reads well)
        set("hand-unit", by);
        set("hand-width", Number((msg.width / by).toPrecision(4)));
        set("hand-count", msg.count);
        set("hand-spacing", Number((msg.spacing / by).toPrecision(6)));
        set("hand-length", ms(msg.length));
        set("hand-period", ms(msg.period));
        set("hand-start", ms(msg.start));
        $("hand-hops").checked = msg.hops;
        $("hand-said").textContent = `found ${msg.bursts} bursts in the box: ${msg.count} channel${msg.count === 1 ? "" : "s"}${msg.hops ? ", hopping" : ""}. Change what is not right, then Add.`;
    },
    saved(msg) { $("plan-text").textContent = `saved ${msg.files.join(", ")}`; },
    error(msg) { refused = msg.text; $("hand-said").textContent = msg.text; side(); },
};

// the burst of the map under the pointer, its place in the list; -1: none
function under(e) {
    const c = $("burst-map"), r = c.getBoundingClientRect(), [t0, t1, f0, f1] = view;
    const t = t0 + (e.clientX - r.left - LEFT) / (c.width - LEFT) * (t1 - t0), f = f1 - (e.clientY - r.top) / (c.height - BOTTOM) * (f1 - f0);
    const near = [3 * (t1 - t0) / c.width, 3 * (f1 - f0) / c.height]; // (a thin one is still clicked)
    return found.bursts.findIndex(([a, b, mid, width]) => t >= a - near[0] && t <= b + near[0] && Math.abs(f - mid) <= width / 2 + near[1]);
}

let drag = null;
$("burst-map").addEventListener("pointerdown", e => {
    if (!found) return;
    drag = {x: e.clientX, y: e.clientY, view: [...view], moved: false};
    e.target.setPointerCapture(e.pointerId);
});
$("burst-map").addEventListener("pointermove", e => {
    if (!drag) return;
    const c = e.target, [t0, t1, f0, f1] = drag.view, dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.moved ||= Math.abs(dx) + Math.abs(dy) > 3;
    const dt = -dx / (c.width - LEFT) * (t1 - t0), df = dy / (c.height - BOTTOM) * (f1 - f0);
    view = [t0 + dt, t1 + dt, f0 + df, f1 + df];
    map();
});
$("burst-map").addEventListener("pointerup", e => {
    if (drag && !drag.moved) {
        const i = under(e);
        if (i >= 0) {
            const [a, b, f, width, snr, k] = found.bursts[i];
            if (k >= 0 && k !== chosen) choose(k);
            $("bursts-where").textContent = `burst at ${sec(a)}, ${sec(b - a)} long, ${hz(f + found.cf)}, ${hz(width)} wide, ${snr.toFixed(1)} dB`;
        }
    }
    drag = null;
});
$("burst-map").addEventListener("dblclick", e => {
    const i = found ? under(e) : -1;
    if (i >= 0) shell.send({type: "bursts_open", burst: i});
});
$("burst-map").addEventListener("wheel", e => {
    if (!found) return;
    e.preventDefault();
    const c = e.currentTarget, r = c.getBoundingClientRect(), grow = e.deltaY > 0 ? 1.25 : 0.8;
    const [t0, t1, f0, f1] = view;
    if (e.shiftKey) { // (frequency)
        const at = f1 - (e.clientY - r.top) / (c.height - BOTTOM) * (f1 - f0);
        view = [t0, t1, at + (f0 - at) * grow, at + (f1 - at) * grow];
    } else {
        const at = t0 + (e.clientX - r.left - LEFT) / (c.width - LEFT) * (t1 - t0);
        view = [at + (t0 - at) * grow, at + (t1 - at) * grow, f0, f1];
    }
    map();
}, {passive: false});

$("bursts-find").addEventListener("click", () => shell.send({type: "bursts_find"}));
$("bursts-whole").addEventListener("click", () => { whole(); map(); });
$("fold-ms").addEventListener("input", fold);
for (const [id, by] of [["fold-half", 0.5], ["fold-twice", 2]]) $(id).addEventListener("click", () => {
    $("fold-ms").value = Number((Number($("fold-ms").value) * by).toPrecision(9)) || "";
    fold();
});
$("plan-save").addEventListener("submit", e => {
    e.preventDefault();
    shell.send({type: "bursts_save", group: chosen, name: $("plan-name").value.trim()});
});
window.addEventListener("resize", () => { if (shell.is("workbench")) redraw(); });
// (the map or the fold opened or shut: what is under them is another height)
for (const id of ["bursts-top", "folding"]) $(id).addEventListener("toggle", () => window.dispatchEvent(new Event("resize")));

shell.view("bursts", {
    handle: msg => SAID[msg.type]?.(msg),
    link: () => ({}),
    reopen() {},
    shown() { redraw(); },
});
}
