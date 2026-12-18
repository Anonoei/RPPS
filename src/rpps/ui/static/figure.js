"use strict";
// One renderer for the Workbench's figures (rpps.ui.figures): panels one under the other, each two axes with lines, bars,
// dots, boxes or cells on them, the view's controls above and what it found in words. Pointing reads the axes

const figures = (() => {
    const NAMES = new Set(["amplitude", "phase", "frequency", "eye", "analog", "persistence", "lines", "cyclic", "ofdm", "autocorrelation", "sync", "columns",
                           "evm", "soft", "symbol_raster", "impulse", "bursts", "hops", "time_plan", "burst_stats", "timeline"]);
    const MARKS = 8; // as theme.css has them
    const PAD = {left: 58, right: 12, top: 8, bottom: 30};

    const theme = name => getComputedStyle(document.body).getPropertyValue(`--${name}`);
    const tone = k => theme(`mark-${((k % MARKS) + MARKS) % MARKS}`);
    const PREFIXED = new Set(["Hz", "s"]);
    function said(v, unit, span) {
        if (!Number.isFinite(v)) return "";
        if (PREFIXED.has(unit)) {
            const big = Math.max(Math.abs(v), span / 10);
            for (const [f, p] of [[1e9, "G"], [1e6, "M"], [1e3, "k"], [1, ""], [1e-3, "m"], [1e-6, "µ"], [1e-9, "n"]])
                if (big >= f || f === 1e-9) return `${Number((v / f).toPrecision(4))} ${p}${unit}`;
        }
        return `${Number(v.toPrecision(4)).toLocaleString()}${unit === "%" || unit === "°" ? unit : ""}`;
    }
    function step_of(lo, hi, about) {
        const raw = Math.abs(hi - lo) / Math.max(about, 1), mag = 10 ** Math.floor(Math.log10(raw));
        return [1, 2, 5, 10].map(m => m * mag).find(s => s >= raw);
    }
    function every(lo, hi, step) {
        const a = Math.min(lo, hi), b = Math.max(lo, hi), out = [];
        for (let v = Math.ceil(a / step - 1e-6) * step; v <= b + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
        return out;
    }
    const MINOR = 5; // parts a major grid step is cut in
    const NEAR = 4;  // px a press may move and still be a click
    const WHEEL = 0.0015;
    const SETTLE = 250; // ms a zoom is still for before its detail is asked for

    // full: the axis as the figure has it, for what is drawn from its ends (bars' foot, an image's corners)
    const SERIES = {
        line(g, s, X, Y) {
            g.strokeStyle = tone(s.tone);
            g.lineWidth = 1;
            g.lineJoin = "round";
            g.beginPath();
            let down = false;
            s.y.forEach((v, i) => {
                if (v === null) { down = false; return; }
                const x = X(s.x ? s.x[i] : s.x0 + i * s.dx), y = Y(v);
                if (down) g.lineTo(x, y); else g.moveTo(x, y);
                down = true;
            });
            g.stroke();
        },
        traces(g, s, X, Y) {
            g.strokeStyle = tone(0);
            g.lineWidth = 0.8;
            g.globalAlpha = Math.min(0.7, Math.max(0.06, 10 / s.ys.length));
            for (const ys of s.ys) {
                g.beginPath();
                ys.forEach((v, i) => g[i ? "lineTo" : "moveTo"](X(s.x0 + i * s.dx), Y(v)));
                g.stroke();
            }
            g.globalAlpha = 1;
        },
        bars(g, s, X, Y, full) {
            g.fillStyle = g.strokeStyle = tone(s.tone);
            g.lineWidth = 1;
            const low = full.y.lo, base = Y(Math.min(0, low));
            s.y.forEach((v, i) => {
                if (v === null) return;
                const a = X(s.x0 + (i - 0.42) * s.dx), b = X(s.x0 + (i + 0.42) * s.dx), y = Y(low < 0 ? v + low : v);
                g.globalAlpha = 0.35;
                g.fillRect(a, Math.min(y, base), Math.max(b - a, 1), Math.abs(base - y));
                g.globalAlpha = 1;
                g.beginPath();
                if (b - a > 3) { g.moveTo(a, base); g.lineTo(a, y); g.lineTo(b, y); g.lineTo(b, base); }
                else { g.moveTo((a + b) / 2, base); g.lineTo((a + b) / 2, y); }
                g.stroke();
            });
        },
        dots(g, s, X, Y) {
            s.x.forEach((v, i) => {
                g.fillStyle = g.strokeStyle = tone(s.tones[i]);
                g.beginPath();
                g.arc(X(v), Y(s.y[i]), 2.75, 0, 2 * Math.PI);
                g.globalAlpha = 0.5;
                g.fill();
                g.globalAlpha = 1;
                g.stroke();
            });
        },
        rects(g, s, X, Y) {
            g.lineWidth = 1;
            for (const [x0, x1, y0, y1, k] of s.r) {
                const a = X(x0), b = X(x1), c = Y(y0), d = Y(y1);
                g.fillStyle = g.strokeStyle = tone(k);
                g.globalAlpha = b - a > 3 && Math.abs(d - c) > 3 ? 0.3 : 0.85;
                g.fillRect(a, Math.min(c, d), Math.max(b - a, 1), Math.max(Math.abs(d - c), 1));
                g.globalAlpha = 1;
                if (b - a > 3 && Math.abs(d - c) > 3) g.strokeRect(a, Math.min(c, d), b - a, Math.abs(d - c));
            }
        },
        cells(g, s, X, Y, full) {
            s.bytes ??= Uint8Array.from(atob(s.cells), c => c.charCodeAt(0));
            const x = X(full.x.lo), y = Y(full.y.hi);
            g.save();
            g.translate(x, y);
            plotting.image(g, s.bytes, s.cols, s.rows, X(full.x.hi) - x, Y(full.y.lo) - y);
            g.restore();
        },
    };

    function mapping(p, box) {
        return {X: v => box.x + (v - p.x.lo) / (p.x.hi - p.x.lo) * box.w, Y: v => box.y + box.h - (v - p.y.lo) / (p.y.hi - p.y.lo) * box.h};
    }

    function grid(g, p, box, X, Y, over) {
        const rule = (v, up, alpha) => {
            g.globalAlpha = alpha;
            g.beginPath();
            if (up) { const x = Math.round(X(v)) + 0.5; g.moveTo(x, box.y); g.lineTo(x, box.y + box.h); }
            else { const y = Math.round(Y(v)) + 0.5; g.moveTo(box.x, y); g.lineTo(box.x + box.w, y); }
            g.stroke();
        };
        g.strokeStyle = theme(over ? "text" : "text-muted");
        g.lineWidth = 1;
        for (const [axis, up, about] of [[p.x, true, box.w / 90], [p.y, false, box.h / 40]]) {
            if (!up && p.y.names) { p.y.names.forEach((_, k) => rule(k, false, 0.12)); continue; }
            const step = step_of(axis.lo, axis.hi, about);
            if (!over) for (const v of every(axis.lo, axis.hi, step / MINOR)) rule(v, up, 0.055);
            for (const v of every(axis.lo, axis.hi, step)) rule(v, up, v === 0 && !over ? 0.38 : over ? 0.12 : 0.17);
        }
        g.globalAlpha = 1;
    }

    function panel(g, p, full, box, hidden) {
        const {X, Y} = mapping(p, box), image = p.series.some(s => s.as === "cells");
        g.save();
        g.beginPath();
        g.rect(box.x, box.y, box.w, box.h);
        g.clip();
        if (!image) grid(g, p, box, X, Y, false);
        for (const s of p.series) {
            if (hidden.has(s.name)) continue;
            SERIES[s.as](g, s, X, Y, full);
            if (s.as === "cells") grid(g, p, box, X, Y, true);
        }
        g.strokeStyle = theme("warning");
        g.setLineDash([4, 4]);
        g.lineWidth = 1;
        for (const m of p.marks) {
            g.beginPath();
            if (m.x !== undefined) { g.moveTo(X(m.x), box.y); g.lineTo(X(m.x), box.y + box.h); }
            else { g.moveTo(box.x, Y(m.y)); g.lineTo(box.x + box.w, Y(m.y)); }
            g.stroke();
        }
        g.restore();
        g.setLineDash([]);
        g.strokeStyle = theme("border");
        g.strokeRect(box.x + 0.5, box.y + 0.5, box.w, box.h);
        g.fillStyle = theme("text-muted");
        g.font = "10px monospace";
        const tick = (x0, y0, x1, y1) => { g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); };
        g.textAlign = "center";
        g.textBaseline = "top";
        for (const v of every(p.x.lo, p.x.hi, step_of(p.x.lo, p.x.hi, box.w / 90))) {
            const x = Math.round(X(v)) + 0.5;
            tick(x, box.y + box.h, x, box.y + box.h + 4);
            g.fillText(said(v, p.x.unit, Math.abs(p.x.hi - p.x.lo)), x, box.y + box.h + 6);
        }
        if (p.x.label) g.fillText(p.x.label, box.x + box.w / 2, box.y + box.h + 19);
        g.textAlign = "right";
        g.textBaseline = "middle";
        const up = p.y.names ? p.y.names.map((n, k) => [k, n.length > 9 ? `${n.slice(0, 8)}…` : n])
            : every(p.y.lo, p.y.hi, step_of(p.y.lo, p.y.hi, box.h / 40)).map(v => [v, said(v, p.y.unit, Math.abs(p.y.hi - p.y.lo))]);
        for (const [v, text] of up) {
            const y = Math.round(Y(v)) + 0.5;
            if (y < box.y - 1 || y > box.y + box.h + 1) continue;
            tick(box.x - 4, y, box.x, y);
            g.fillText(text, box.x - 7, y);
        }
        const label = p.y.label || (p.y.unit === "dB" ? "dB" : "");
        if (label) {
            g.textAlign = "left";
            g.textBaseline = "top";
            g.fillText(label, box.x + 5, box.y + 4);
        }
        // the lines' names, top right; a click hides one
        const keys = [];
        let right = box.x + box.w - 6;
        g.textAlign = "right";
        g.textBaseline = "top";
        for (const s of p.series.filter(s => s.name).reverse()) {
            const w = g.measureText(s.name).width;
            g.globalAlpha = hidden.has(s.name) ? 0.4 : 1;
            g.fillStyle = theme("text");
            g.fillText(s.name, right, box.y + 5);
            g.fillStyle = tone(s.tone);
            g.fillRect(right - w - 17, box.y + 9, 12, 2);
            keys.push({name: s.name, x: right - w - 19, y: box.y, w: w + 23, h: 20});
            right -= w + 30;
        }
        g.globalAlpha = 1;
        return keys;
    }

    // ---- time shared between the figures shown: one zoom, one cursor
    const mounted = new Set();
    let linking = localStorage.getItem("link_time") !== "off";
    let cursor = () => {}; // told the time [s] under the pointer, or null: for views that are no figures
    const timed = p => p.x.unit === "s" && p.x.label === "time";
    function shown_now() {
        for (const s of mounted) if (!s.canvas.isConnected) mounted.delete(s);
        return mounted;
    }
    function share(state, lead) {
        if (!linking || !timed(lead.full)) return;
        const v = state.views[lead.i]?.x ?? null;
        for (const s of shown_now()) {
            let moved = false;
            s.figure?.panels.forEach((q, i) => {
                if ((s === state && i === lead.i) || !timed(q)) return;
                if (!v) { moved ||= !!s.views[i]; s.views[i] = undefined; return; }
                const lo = Math.max(v.lo, q.x.lo), hi = Math.min(v.hi, q.x.hi);
                if (!(hi > lo)) return; // (it holds none of that time: left as it is)
                s.views[i] = {...s.views[i], x: {lo, hi}};
                moved = true;
            });
            if (moved) { paint(s); refine(s); }
        }
    }
    function point_all(state) {
        const at = state.hover, b = at && inside(state, at.x, at.y);
        const t = linking && b && timed(b.p) ? value(b, at.x, at.y).x : null;
        for (const s of shown_now()) {
            s.elsewhere = s === state ? null : t;
            point(s);
        }
        cursor(t);
    }

    function marks_of(g, state, b) {
        const at = state.markers[b.i];
        if (!at?.length) return;
        const {p, box} = b, {X} = mapping(p, box);
        g.save();
        g.font = "10px monospace";
        g.textBaseline = "middle";
        at.forEach((v, k) => {
            const x = Math.round(X(v)) + 0.5;
            if (x < box.x || x > box.x + box.w) return;
            g.strokeStyle = g.fillStyle = theme("success");
            g.beginPath(); g.moveTo(x, box.y); g.lineTo(x, box.y + box.h); g.stroke();
            g.fillRect(x - 7, box.y + 22, 14, 14);
            g.fillStyle = theme("text-on-light");
            g.textAlign = "center";
            g.fillText(String(k + 1), x, box.y + 30);
        });
        const lines = at.slice(1).map((v, k) => {
            const d = v - at[k], seconds = {s: 1, ms: 1e-3}[p.x.unit];
            return `${k + 1}→${k + 2}  Δ ${said(d, p.x.unit, Math.abs(d))}` + (seconds && d ? `  (${said(1 / Math.abs(d * seconds), "Hz", 0)})` : "");
        });
        if (lines.length) {
            const w = Math.max(...lines.map(t => g.measureText(t).width)) + 12, h = lines.length * 14 + 6, top = box.y + box.h - h - 4;
            g.fillStyle = theme("bg-raised");
            g.globalAlpha = 0.9;
            g.fillRect(box.x + 4, top, w, h);
            g.globalAlpha = 1;
            g.fillStyle = theme("text");
            g.textAlign = "left";
            lines.forEach((t, k) => g.fillText(t, box.x + 10, top + 10 + k * 14));
        }
        g.restore();
    }

    // what a right click offers: markers here, and what the pane's owner does with a place or a stretch
    function offered(state, e) {
        const at = place(state, e), b = inside(state, at.x, at.y);
        if (!b) return;
        const {x, y} = value(b, at.x, at.y), marked = state.markers[b.i] ?? [];
        const items = [["Add a marker here", () => { (state.markers[b.i] ??= []).push(x); paint(state); }]];
        if (marked.length) items.push(["Clear markers", () => { delete state.markers[b.i]; paint(state); }]);
        let span = marked.length > 1 ? [Math.min(...marked), Math.max(...marked)] : null, of = "between the markers";
        const box = b.p.series.filter(s => s.as === "rects").flatMap(s => s.r).find(([x0, x1, y0, y1]) => x >= x0 && x <= x1 && y >= Math.min(y0, y1) && y <= Math.max(y0, y1));
        if (box && timed(b.p)) { span = [box[0], box[1]]; of = "this burst"; }
        items.push(...state.menu(state.p, {axis: b.p.x, x, span, of}));
        context(e, items);
    }

    // the span selected in the Workbench ({span: [first, stop) of the layer's items, fs: its rate}), over a panel whose x axis is
    // time or the layer's own items
    const ITEMS = new Set(["sample", "symbol", "place"]);
    function selected_in(g, selection, p, box) {
        if (!selection) return;
        const [first, stop] = selection.span, time = p.x.unit === "s" && p.x.label === "time";
        if (!time && !(ITEMS.has(p.x.label) && !p.x.unit)) return;
        if (time && !selection.fs) return;
        const lo = time ? first / selection.fs : first, hi = time ? stop / selection.fs : stop;
        const X = v => box.x + (v - p.x.lo) / (p.x.hi - p.x.lo) * box.w;
        const a = Math.max(box.x, Math.min(X(lo), X(hi))), b = Math.min(box.x + box.w, Math.max(X(lo), X(hi)));
        if (b < box.x || a > box.x + box.w) return;
        g.save();
        g.globalAlpha = 0.25;
        g.fillStyle = theme("success");
        g.fillRect(a, box.y, Math.max(2, b - a), box.h);
        g.restore();
    }

    function sized(canvas, r) {
        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.round(r.width * dpr);
        canvas.height = Math.round(r.height * dpr);
        const g = canvas.getContext("2d");
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        return g;
    }
    function paint(state) {
        const {canvas, figure} = state, r = canvas.parentElement.getBoundingClientRect(), g = sized(canvas, r);
        state.boxes = [];
        state.fit.hidden = !state.views.some(Boolean);
        state.save.hidden = !figure?.panels.length;
        const n = figure?.panels.length;
        if (n && r.width >= PAD.left + PAD.right + 20) {
            const each = r.height / n;
            figure.panels.forEach((full, i) => {
                const box = {x: PAD.left, y: i * each + PAD.top, w: r.width - PAD.left - PAD.right, h: each - PAD.top - PAD.bottom};
                if (box.h < 20) return;
                const v = state.views[i], p = v ? {...full, x: {...full.x, ...v.x}, y: {...full.y, ...v.y}} : full;
                state.boxes.push({p, full, box, i, keys: panel(g, p, full, box, state.hidden)});
                marks_of(g, state, state.boxes.at(-1));
                selected_in(g, state.selection, p, box);
            });
        }
        point(state);
    }

    function inside(state, x, y) {
        return state.boxes.find(({box}) => x >= box.x && x <= box.x + box.w && y >= box.y && y <= box.y + box.h);
    }
    function value({p, box}, x, y) {
        return {p, x: p.x.lo + (x - box.x) / box.w * (p.x.hi - p.x.lo), y: p.y.hi - (y - box.y) / box.h * (p.y.hi - p.y.lo)};
    }
    function place(state, e) {
        const r = state.canvas.getBoundingClientRect();
        return {x: e.clientX - r.left, y: e.clientY - r.top};
    }
    function under(state, e) {
        const {x, y} = place(state, e), b = inside(state, x, y);
        return b ? value(b, x, y) : null;
    }
    function words({p, x, y}) {
        const along = `${p.x.label ? `${p.x.label} ` : ""}${said(x, p.x.unit, Math.abs(p.x.hi - p.x.lo))}`;
        const up = p.y.names ? p.y.names[Math.round(y)] ?? "" : said(y, p.y.unit, Math.abs(p.y.hi - p.y.lo));
        return `${along}\n${p.y.label ? `${p.y.label} ` : ""}${up}`;
    }
    function measured(state, drag) {
        const a = value(drag.on, drag.x, drag.y), b = value(drag.on, drag.to.x, drag.to.y), p = a.p;
        const dx = Math.abs(b.x - a.x), dy = Math.abs(b.y - a.y);
        let text = `Δ ${p.x.label || "x"} ${said(dx, p.x.unit, dx)}`;
        const seconds = {s: 1, ms: 1e-3}[p.x.unit];
        if (seconds && dx) text += `  (${said(1 / (dx * seconds), "Hz", 0)})`;
        if (!p.y.names) text += `\nΔ ${p.y.label || "y"} ${said(dy, p.y.unit, dy)}`;
        return text;
    }

    // the crosshair and a drag's box, on their own canvas over the plot
    function point(state) {
        const g = sized(state.over, state.canvas.parentElement.getBoundingClientRect());
        const at = state.drag?.to ?? state.hover, b = state.drag?.on ?? (at && inside(state, at.x, at.y));
        if (state.elsewhere !== null) { // (the time pointed at in another view)
            g.strokeStyle = theme("text");
            g.globalAlpha = 0.35;
            g.setLineDash([3, 3]);
            for (const q of state.boxes) {
                if (!timed(q.p) || state.elsewhere < q.p.x.lo || state.elsewhere > q.p.x.hi) continue;
                const x = Math.round(mapping(q.p, q.box).X(state.elsewhere)) + 0.5;
                g.beginPath(); g.moveTo(x, q.box.y); g.lineTo(x, q.box.y + q.box.h); g.stroke();
            }
            g.setLineDash([]);
            g.globalAlpha = 1;
        }
        if (!at || !b) return;
        const {box} = b;
        g.strokeStyle = theme("text");
        g.lineWidth = 1;
        if (state.drag?.moved) {
            const x = Math.min(state.drag.x, at.x), y = Math.min(state.drag.y, at.y), w = Math.abs(at.x - state.drag.x), h = Math.abs(at.y - state.drag.y);
            g.fillStyle = theme(state.drag.measure ? "warning" : "info");
            g.globalAlpha = 0.15;
            g.fillRect(x, y, w, h);
            g.globalAlpha = 0.8;
            g.strokeStyle = g.fillStyle;
            g.strokeRect(x + 0.5, y + 0.5, w, h);
            g.globalAlpha = 1;
            return;
        }
        g.globalAlpha = 0.35;
        g.setLineDash([3, 3]);
        g.beginPath();
        g.moveTo(Math.round(at.x) + 0.5, box.y); g.lineTo(Math.round(at.x) + 0.5, box.y + box.h);
        g.moveTo(box.x, Math.round(at.y) + 0.5); g.lineTo(box.x + box.w, Math.round(at.y) + 0.5);
        g.stroke();
        g.setLineDash([]);
        g.globalAlpha = 1;
        // where the lines meet the axes, in the axes' words
        const {p, x, y} = value(b, at.x, at.y);
        g.font = "10px monospace";
        g.textBaseline = "middle";
        const tag = (text, left, top) => {
            const w = g.measureText(text).width + 8;
            left = Math.max(0, left(w));
            g.fillStyle = theme("bg-raised");
            g.fillRect(left, top, w, 15);
            g.fillStyle = theme("text-strong");
            g.textAlign = "left";
            g.fillText(text, left + 4, top + 8);
        };
        tag(said(x, p.x.unit, Math.abs(p.x.hi - p.x.lo)), w => Math.min(at.x - w / 2, box.x + box.w - w), box.y + box.h + 3);
        tag(p.y.names ? (p.y.names[Math.round(y)] ?? "").slice(0, 9) : said(y, p.y.unit, Math.abs(p.y.hi - p.y.lo)), w => box.x - w - 2, at.y - 7);
    }

    function zoom(state, b, x, y) {
        state.views[b.i] = {x, ...(b.p.y.names ? {} : {y})};
        paint(state);
        refine(state);
        share(state, b);
    }
    function unzoom(state) {
        state.views = [];
        paint(state);
        refine(state);
        const lead = state.boxes.find(b => timed(b.full));
        if (lead) share(state, lead);
    }
    // a long trace comes thinned: once a zoom has settled, what it shows is asked for at its own detail
    function refine(state) {
        clearTimeout(state.settle);
        state.settle = setTimeout(() => {
            const want = {};
            state.views.forEach((v, i) => {
                if (v && state.figure?.panels[i]?.series.some(s => s.as === "line")) want[i] = [v.x.lo, v.x.hi];
            });
            const said = Object.keys(want).length ? want : null;
            if (JSON.stringify(said) === JSON.stringify(state.p.view ?? null)) return;
            state.p.view = said;
            state.again();
        }, SETTLE);
    }
    function wheeled(state, e) {
        const at = place(state, e), b = inside(state, at.x, at.y);
        if (!b) return;
        e.preventDefault();
        const grow = Math.exp(e.deltaY * WHEEL), c = value(b, at.x, at.y);
        const about = (axis, v) => ({lo: v + (axis.lo - v) * grow, hi: v + (axis.hi - v) * grow});
        const upward = e.shiftKey || e.ctrlKey;
        const x = upward ? {lo: b.p.x.lo, hi: b.p.x.hi} : about(b.p.x, c.x), y = upward ? about(b.p.y, c.y) : {lo: b.p.y.lo, hi: b.p.y.hi};
        const axis = upward ? "y" : "x", now = upward ? y : x;
        if (Math.abs(now.hi - now.lo) >= Math.abs(b.full[axis].hi - b.full[axis].lo)) { now.lo = b.full[axis].lo; now.hi = b.full[axis].hi; }
        zoom(state, b, x, y);
    }
    function save(state) {
        const out = document.createElement("canvas");
        out.width = state.canvas.width;
        out.height = state.canvas.height;
        const g = out.getContext("2d");
        g.fillStyle = theme("bg-dark");
        g.fillRect(0, 0, out.width, out.height);
        g.drawImage(state.canvas, 0, 0);
        Object.assign(document.createElement("a"), {href: out.toDataURL("image/png"), download: `${state.p.type}.png`}).click();
    }

    function controls(state, list) {
        const key = JSON.stringify(list);
        if (key === state.drawn_controls) return; // (left alone while nothing of them changed: one may be being typed in)
        state.drawn_controls = key;
        const p = state.p, mine = p.opts[p.type] ??= {};
        state.bar.replaceChildren(...list.map(c => {
            const label = el("label", c.label);
            const input = c.kind === "select" ? el("select") : el("input");
            if (c.kind === "select") input.append(...c.options.map(o => Object.assign(el("option", o), {value: o})));
            else {
                input.type = c.kind === "number" ? "number" : "text";
                if (c.kind === "number") input.step = "any";
                input.placeholder = c.hint;
                input.spellcheck = false;
            }
            input.value = c.value;
            input.addEventListener("change", () => {
                mine[c.key] = input.value;
                state.changed();
            });
            label.append(input);
            return label;
        }));
    }

    const states = new WeakMap();
    function mount(p, body, {changed, again, pick, menu}) {
        p.view = null;
        states.get(p)?.watch.disconnect();
        body.classList.add("figure");
        const bar = el("div", undefined, "figure-controls"), note = el("div", "", "figure-note"), plot = el("div", undefined, "figure-plot"), canvas = el("canvas");
        const over = el("canvas", undefined, "figure-over"), tools = el("div", undefined, "figure-tools");
        const fit = el("button", "Fit"), png = el("button", "PNG");
        fit.title = "Show all of it again (or double-click)";
        png.title = "Save this plot as a picture";
        fit.hidden = png.hidden = true;
        tools.append(fit, png);
        plot.append(canvas, over, tools);
        plot.title = "";
        body.append(bar, note, plot);
        const state = {p, bar, note, canvas, over, fit, save: png, changed, again, menu, markers: {}, elsewhere: null, figure: null, boxes: [], drawn_controls: null,
                       views: [], axes: null, hidden: new Set(), hover: null, drag: null};
        mounted.add(state);
        over.addEventListener("contextmenu", e => offered(state, e));
        fit.addEventListener("click", () => unzoom(state));
        png.addEventListener("click", () => save(state));
        over.addEventListener("wheel", e => wheeled(state, e), {passive: false});
        over.addEventListener("dblclick", () => unzoom(state));
        over.addEventListener("pointerdown", e => {
            const at = place(state, e), on = inside(state, at.x, at.y);
            state.dragged = false;
            if (e.button || !on) return;
            over.setPointerCapture(e.pointerId);
            state.drag = {...at, on, to: at, moved: false, measure: e.shiftKey};
        });
        over.addEventListener("pointermove", e => {
            const at = place(state, e), d = state.drag;
            state.hover = at;
            if (d) {
                d.to = {x: Math.min(d.on.box.x + d.on.box.w, Math.max(d.on.box.x, at.x)), y: Math.min(d.on.box.y + d.on.box.h, Math.max(d.on.box.y, at.y))};
                d.moved ||= Math.hypot(at.x - d.x, at.y - d.y) > NEAR;
            }
            point_all(state);
        });
        over.addEventListener("pointerleave", () => { state.hover = null; point_all(state); });
        over.addEventListener("pointercancel", () => { state.drag = null; point(state); });
        over.addEventListener("pointerup", () => {
            const d = state.drag;
            state.drag = null;
            state.dragged = !!d?.moved;
            if (d?.moved && !d.measure && Math.abs(d.to.x - d.x) > NEAR) {
                const a = value(d.on, d.x, d.y), b = value(d.on, d.to.x, d.to.y), q = d.on.p;
                const flip = (axis, u, v) => (axis.hi > axis.lo) === (u < v) ? {lo: u, hi: v} : {lo: v, hi: u};
                // (a flat drag zooms along x alone)
                zoom(state, d.on, flip(q.x, a.x, b.x), Math.abs(d.to.y - d.y) > 4 * NEAR ? flip(q.y, a.y, b.y) : {lo: q.y.lo, hi: q.y.hi});
            } else point(state);
        });
        state.watch = new ResizeObserver(() => paint(state));
        state.watch.observe(plot);
        plotting.readout(plot, (x, y, e) => {
            if (e.target.closest(".figure-tools")) return null;
            if (state.drag?.moved) return state.drag.measure ? measured(state, state.drag) : null;
            const at = under(state, e);
            return at ? words(at) : null;
        });
        over.addEventListener("click", e => {
            if (state.dragged) return;
            const c = place(state, e);
            const key = state.boxes.flatMap(b => b.keys).find(k => c.x >= k.x && c.x <= k.x + k.w && c.y >= k.y && c.y <= k.y + k.h);
            if (key) {
                if (!state.hidden.delete(key.name)) state.hidden.add(key.name);
                paint(state);
                return;
            }
            const at = under(state, e);
            if (!at?.p.pick || !pick[at.p.pick]) return;
            // (the marked place nearest the click, where one is near)
            const near = at.p.marks.map(m => m.x).filter(v => v !== undefined).sort((a, b) => Math.abs(a - at.x) - Math.abs(b - at.x))[0];
            pick[at.p.pick](Math.round(near !== undefined && Math.abs(near - at.x) < (at.p.x.hi - at.p.x.lo) / 60 ? near : at.x));
        });
        states.set(p, state);
    }
    function draw(p, body, buffer, selection = null) {
        const state = states.get(p);
        if (!state || !body.contains(state.canvas)) return;
        state.selection = selection;
        if (state.buffer !== buffer) {
            state.buffer = buffer;
            state.figure = JSON.parse(new TextDecoder().decode(buffer));
            const axes = JSON.stringify(state.figure.panels.map(q => [q.x, q.y]));
            if (axes !== state.axes) { state.views = []; state.markers = {}; state.p.view = null; } // (a zoom is kept while the axes are the same)
            state.axes = axes;
            controls(state, state.figure.controls);
            state.note.textContent = state.figure.note;
        }
        paint(state);
    }

    return {has: type => NAMES.has(type), mount, draw,
            link(on) { if (on !== undefined) localStorage.setItem("link_time", (linking = on) ? "on" : "off"); return linking; },
            cursor(told) { cursor = told; }};
})();
