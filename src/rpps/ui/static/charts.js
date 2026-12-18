"use strict";
// The charts the pages draw, in one place so that no page draws its own again: each takes plain data (what the server said, or
// the page measured) and gives back an SVG, with its axes, tick labels and grid. `charts.chart` is the frame the others are
// drawn in; a chart that is no plot of numbers (a register, a trellis, the fields of a frame) is drawn to scale or in order and says so.
// Every label is put in as text, never as HTML
const charts = (() => {
    const NS = "http://www.w3.org/2000/svg";

    const svg = (tag, attrs, ...children) => {
        const e = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
        e.append(...children);
        return e;
    };

    // a chart with its grid: x and y are [[value, label]] ticks, fx and fy turn a value into a place in the plot area
    const M = {left: 52, right: 12, top: 10, bottom: 34};

    function chart(w, h, {xs, ys, fx, fy, xname, yname}) {
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot curve"});
        for (const [v, label] of xs) {
            g.append(svg("line", {x1: fx(v), x2: fx(v), y1: M.top, y2: h - M.bottom, class: "grid"}), svg("text", {x: fx(v), y: h - M.bottom + 14}, label));
        }
        for (const [v, label] of ys) {
            g.append(svg("line", {x1: M.left, x2: w - M.right, y1: fy(v), y2: fy(v), class: v === 0 ? "axis" : "grid"}), svg("text", {x: M.left - 6, y: fy(v) + 3, class: "yl"}, label));
        }
        g.append(svg("rect", {x: M.left, y: M.top, width: w - M.left - M.right, height: h - M.top - M.bottom, class: "frame"}),
            svg("text", {x: (M.left + w - M.right) / 2, y: h - 4, class: "name"}, xname),
            svg("text", {x: 10, y: (M.top + h - M.bottom) / 2, class: "name", transform: `rotate(-90 10 ${(M.top + h - M.bottom) / 2})`}, yname));
        return g;
    }

    // round tick values from lo to hi, about `want` of them
    function ticks(lo, hi, want = 4) {
        const raw = (hi - lo) / want || 1, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(m => m * mag).find(m => m >= raw);
        const out = [];
        for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : +v.toPrecision(10));
        return out;
    }

    function curve(values, xname = "sample", yname = "amplitude", w = 700, origin = 0) {
        const h = 210, lo = Math.min(0, ...values), hi = Math.max(0, ...values), span = hi - lo || 1, n = Math.max(1, values.length - 1);
        const fy = v => M.top + (hi - v) / span * (h - M.top - M.bottom), fx = i => M.left + i / n * (w - M.left - M.right);
        const ys = ticks(lo, hi).map(v => [v, String(v)]);
        const g = chart(w, h, {xs: ticks(-origin, n - origin, 6).map(v => [v + origin, String(v)]), ys, fx, fy, xname, yname});
        g.append(svg("polyline", {points: values.map((v, i) => `${fx(i).toFixed(1)},${fy(v).toFixed(1)}`).join(" ")}));
        return g;
    }

    function response(db, w = 700) {
        const h = 210, lo = Math.floor(Math.min(-80, Math.min(...db)) / 20) * 20, hi = Math.max(0, Math.ceil(Math.max(...db) / 10) * 10), n = Math.max(1, db.length - 1);
        const fy = v => M.top + (hi - v) / (hi - lo) * (h - M.top - M.bottom), fx = f => M.left + f / 0.5 * (w - M.left - M.right);
        const ys = []; for (let v = hi; v >= lo; v -= 20) ys.push([v, `${v}`]);
        const g = chart(w, h, {xs: [0, .1, .2, .3, .4, .5].map(f => [f, String(f)]), ys, fx, fy, xname: "frequency (fraction of the sample rate)", yname: "gain (dB)"});
        g.append(svg("polyline", {points: db.map((v, i) => `${fx(i / n * 0.5).toFixed(1)},${fy(Math.max(v, lo)).toFixed(1)}`).join(" ")}));
        return g;
    }

    // bars of `values`, each under its label (or its place): the x and y names are the chart's; log: the heights on a log axis
    function bars(values, {labels, xname = "branch", yname = "delay"} = {}) {
        const w = 700, h = 220, top = Math.max(...values, 1), n = values.length, bw = (w - M.left - M.right) / n, fy = v => M.top + (1 - v / top) * (h - M.top - M.bottom);
        const xs = labels ? labels.map((t, i) => [M.left + (i + 0.5) * bw, t]) : ticks(0, n - 1, 8).map(v => [M.left + (v + 0.5) * bw, String(v)]);
        const g = chart(w, h, {xs, ys: ticks(0, top, 4).map(v => [v, v >= 1e4 ? v.toExponential(1) : String(v)]), fx: v => v, fy, xname, yname});
        values.forEach((v, i) => g.append(svg("rect", {x: M.left + i * bw + 0.5, width: Math.max(1, bw - 1), y: fy(v), height: h - M.bottom - fy(v), class: "bar"}, svg("title", {}, `${labels?.[i] ?? `${xname} ${i}`}: ${v}`))));
        return g;
    }

    // bands of frequency on a log axis: [[low, high]]; wherever the bands are, the axis spans them, in decades
    function frequency_bands(list, xname = "frequency (Hz)", labels = []) {
        const w = 700, row = 14, h = M.top + M.bottom + Math.min(list.length, 40) * row;
        const lo = Math.floor(Math.log10(Math.min(...list.map(b => b[0])))), hi = Math.ceil(Math.log10(Math.max(...list.map(b => b[1])))) || lo + 1;
        const fx = v => M.left + (Math.log10(v) - lo) / (hi - lo || 1) * (w - M.left - M.right);
        const decades = Array.from({length: hi - lo + 1}, (_, i) => 10 ** (lo + i));
        const g = chart(w, h, {xs: decades.map(v => [v, v >= 1e9 ? `${v / 1e9} G` : v >= 1e6 ? `${v / 1e6} M` : v >= 1e3 ? `${v / 1e3} k` : String(v)]), ys: [], fx, fy: () => 0, xname, yname: "band"});
        list.slice(0, 40).forEach(([a, b], i) => g.append(svg("rect", {x: fx(a), width: Math.max(2, fx(b) - fx(a)), y: M.top + i * row + 2, height: row - 4, class: "bar"}, svg("title", {}, `${a} to ${b}`)), ...labels[i] ? [svg("text", {x: Math.min(fx(b) + 6, 520), y: M.top + i * row + row - 3, class: "ll"}, labels[i])] : []));
        return g;
    }


    function scatter(p) {
        const w = 420, h = 420, S = 360, x0 = 48, y0 = 12, f = v => v / p.n * S;
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot points scatter"});
        for (const v of ticks(0, p.n, 5)) {
            const lab = String(v);
            g.append(svg("line", {x1: x0 + f(v), x2: x0 + f(v), y1: y0, y2: y0 + S, class: "grid"}), svg("text", {x: x0 + f(v), y: y0 + S + 14}, lab),
                svg("line", {x1: x0, x2: x0 + S, y1: y0 + S - f(v), y2: y0 + S - f(v), class: "grid"}), svg("text", {x: x0 - 5, y: y0 + S - f(v) + 3, class: "yl"}, lab));
        }
        g.append(svg("line", {x1: x0, y1: y0 + S, x2: x0 + S, y2: y0, class: "diag"}),
            svg("text", {x: x0 + S / 2, y: h - 6, class: "name"}, "where the bit is going in (position)"),
            svg("text", {x: 10, y: y0 + S / 2, class: "name", transform: `rotate(-90 10 ${y0 + S / 2})`}, "where it comes out (position)"));
        for (const [a, b] of p.points) g.append(svg("circle", {cx: x0 + f(a), cy: y0 + S - f(b), r: 1.8, class: "dot", fill: `hsl(${Math.round(a / p.n * 300)} 70% 60%)`}));
        return g;
    }

    function carriers(p) {
        const w = 700, h = 100, lo = p.runs.some(([a]) => a < 0) ? -p.n_fft / 2 : 0, hi = lo + p.n_fft, x = k => M.left + (k - lo) / (hi - lo) * (w - M.left - M.right);
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot curve"});
        for (const v of ticks(lo, hi, 8)) g.append(svg("line", {x1: x(v), x2: x(v), y1: 10, y2: 56, class: "grid"}), svg("text", {x: x(v), y: 70}, String(v)));
        for (const [a, b] of p.runs) g.append(svg("rect", {x: x(a), y: 18, width: Math.max(1, x(b + 1) - x(a)), height: 30, class: "bar"}, svg("title", {}, `${a} to ${b}`)));
        for (const k of p.pilots) g.append(svg("line", {x1: x(k) + 0.5, x2: x(k) + 0.5, y1: 12, y2: 54, class: "pilot"}));
        g.append(svg("rect", {x: M.left, y: 10, width: w - M.left - M.right, height: 46, class: "frame"}), svg("text", {x: (M.left + w - M.right) / 2, y: 92, class: "name"}, "carrier (bin of the FFT; blue is in use, yellow lines are pilots)"));
        return g;
    }

    function register(p) {
        const cell = 34, n = p.width, w = n * cell + 90, taps = new Set(p.taps);
        const g = svg("svg", {viewBox: `0 0 ${w} 90`, class: "prof-plot curve"});
        g.append(svg("text", {x: 20, y: 38}, p.ends[0]), svg("text", {x: w - 20, y: 38}, p.ends[1]));
        for (let i = 0; i < n; i++) {
            const x0 = 40 + i * cell, tapped = !p.gap && taps.has(i + 1);
            g.append(svg("rect", {x: x0, y: 24, width: cell - 4, height: 28, class: tapped ? "bar" : "cell"}),
                svg("text", {x: x0 + (cell - 4) / 2, y: 42}, `${i + 1}`));
            if (tapped) g.append(svg("text", {x: x0 + (cell - 4) / 2, y: 70}, "⊕"));
            if (p.gap && taps.has(i)) g.append(svg("text", {x: x0 - 2, y: 70}, "⊕"));
        }
        return g;
    }

    // the parity-check matrix: its density (each cell counts the ones it holds) with axes, the split between information and parity bits
    function ldpc(p) {
        const rows = p.grid.length, cols = p.grid[0].length, top = Math.max(...p.grid.flat(), 1);
        const LEVELS = 12, level = v => v ? Math.max(1, Math.ceil(Math.sqrt(v / top) * LEVELS)) : 0, shade = t => 0.12 + 0.88 * t / LEVELS;
        const w = 700, left = 56, right = 14, top0 = 34, width = w - left - right, height = Math.max(110, Math.min(380, Math.round(width * p.rows / p.cols))), h = top0 + height + 64;
        const fx = v => left + v / p.cols * width, fy = v => top0 + v / p.rows * height;
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot curve"});
        g.append(svg("rect", {x: left, y: top0, width, height, class: "empty"}),
            ...p.grid.flatMap((row, i) => { // (runs of one shade across a row are one rectangle)
                const out = [];
                for (let j = 0; j < cols;) {
                    const t = level(row[j]);
                    let k = j + 1;
                    while (k < cols && level(row[k]) === t) k++;
                    if (t) out.push(svg("rect", {x: left + j / cols * width, y: top0 + i / rows * height, width: (k - j) / cols * width + 0.3, height: height / rows + 0.3, fill: "var(--info)", "fill-opacity": shade(t).toFixed(2)}));
                    j = k;
                }
                return out;
            }));
        for (const v of ticks(0, p.cols, 6)) g.append(svg("line", {x1: fx(v), x2: fx(v), y1: top0, y2: top0 + height, class: "grid"}), svg("text", {x: fx(v), y: top0 + height + 14}, String(v)));
        for (const v of ticks(0, p.rows, 4)) g.append(svg("line", {x1: left, x2: left + width, y1: fy(v), y2: fy(v), class: "grid"}), svg("text", {x: left - 6, y: fy(v) + 3, class: "yl"}, String(v)));
        g.append(svg("rect", {x: left, y: top0, width, height, class: "frame"}),
            svg("text", {x: left + width / 2, y: top0 + height + 30, class: "name"}, p.col_name ?? "bit (column of H)"),
            svg("text", {x: 10, y: top0 + height / 2, class: "name", transform: `rotate(-90 10 ${top0 + height / 2})`}, p.row_name ?? "check (row of H)"));
        const split = p.split ?? p.k ?? null;
        if (split !== null) g.append(svg("line", {x1: fx(split), x2: fx(split), y1: top0 - 14, y2: top0 + height, class: "diag"}),
            svg("text", {x: (left + fx(split)) / 2, y: top0 - 18, class: "name"}, `${p.left ?? "information bits"} (${split})`),
            svg("text", {x: (fx(split) + left + width) / 2, y: top0 - 18, class: "name"}, `${p.right ?? "parity bits"} (${p.cols - split})`));
        // the scale: darker is fewer ones in a cell
        const lx = left, ly = top0 + height + 42;
        g.append(svg("text", {x: lx, y: ly + 9, class: "yl"}, "no ones"));
        for (let t = 0; t <= 20; t++) g.append(svg("rect", {x: lx + 8 + t * 8, y: ly, width: 8, height: 10, fill: t ? "var(--info)" : "none", "fill-opacity": t ? shade(Math.ceil(t * LEVELS / 20)).toFixed(2) : 0, stroke: t ? "none" : "var(--border)"}));
        g.append(svg("text", {x: lx + 8 + 21 * 8 + 6, y: ly + 9, class: "ll"}, `${top} ones in a cell (a cell is ${Math.ceil(p.rows / rows)} × ${Math.ceil(p.cols / cols)} of the matrix)`));
        return g;
    }

    // the first checks written out: a dot for each bit a check adds together
    function ldpc_checks(p) {
        const w = 700, left = 56, right = 14, width = w - left - right, row = 7, top0 = 10, height = p.first.length * row, h = top0 + height + 40;
        const fx = v => left + v / p.cols * width;
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot curve"});
        for (const v of ticks(0, p.cols, 6)) g.append(svg("line", {x1: fx(v), x2: fx(v), y1: top0, y2: top0 + height, class: "grid"}), svg("text", {x: fx(v), y: top0 + height + 14}, String(v)));
        p.first.forEach((bits, i) => bits.forEach(b => g.append(svg("rect", {x: fx(b) - 1, y: top0 + i * row + 1, width: 2.4, height: row - 2, class: "bar"}))));
        g.append(svg("rect", {x: left, y: top0, width, height, class: "frame"}), svg("line", {x1: fx(p.k), x2: fx(p.k), y1: top0, y2: top0 + height, class: "diag"}),
            svg("text", {x: left - 6, y: top0 + 8, class: "yl"}, "0"), svg("text", {x: left - 6, y: top0 + height, class: "yl"}, String(p.first.length - 1)),
            svg("text", {x: left + width / 2, y: h - 4, class: "name"}, "bit"), svg("text", {x: 10, y: top0 + height / 2, class: "name", transform: `rotate(-90 10 ${top0 + height / 2})`}, "check"));
        return g;
    }

    // how many bits (or checks) have each count of ones
    function histogram(pairs, xname) {
        const w = 700, h = 150, left = 56, right = 14, top0 = 14, width = w - left - right, big = Math.max(...pairs.map(([, v]) => v)), bw = width / pairs.length;
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot curve"});
        for (const v of ticks(0, big, 3)) g.append(svg("line", {x1: left, x2: left + width, y1: top0 + (1 - v / big) * (h - top0 - 34), y2: top0 + (1 - v / big) * (h - top0 - 34), class: "grid"}),
            svg("text", {x: left - 6, y: top0 + (1 - v / big) * (h - top0 - 34) + 3, class: "yl"}, String(v)));
        pairs.forEach(([deg, n], i) => {
            const bh = n / big * (h - top0 - 34);
            g.append(svg("rect", {x: left + i * bw + bw * 0.15, width: bw * 0.7, y: top0 + (h - top0 - 34) - bh, height: bh, class: "bar"}, svg("title", {}, `${n} with ${deg}`)),
                ...(i % Math.ceil(pairs.length / 16) ? [] : [svg("text", {x: left + i * bw + bw / 2, y: h - 18}, String(deg))]));
        });
        g.append(svg("text", {x: left + width / 2, y: h - 4, class: "name"}, xname));
        return g;
    }

    // a convolutional code's trellis: from each state (the last bits in), where the next bit leads and what is sent
    function trellis(p) {
        // (a long code is drawn as its first butterflies: the states s and s + half both go to 2s and 2s + 1)
        const small = p.states <= 8, half = p.states / 2, stages = small ? 3 : 1, bits = p.state_bits ?? p.con - 1, name = s => bits ? s.toString(2).padStart(bits, "0") : "";
        const left = small ? [...Array(p.states).keys()] : [0, 1, 2, 3].flatMap(b => [b, b + half]), right = small ? left : [...Array(8).keys()];
        const keep = new Set(left), rows = left.length, w = 700, lx = 80, rx = small ? 40 : 90, row = 40, top0 = 26, height = rows * row, h = top0 + height + 26, colw = (w - lx - rx) / stages;
        const x = c => lx + c * colw, yl = s => top0 + row * (left.indexOf(s) + 0.5), yr = s => top0 + row * (right.indexOf(s) + 0.5);
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot curve"});
        for (let c = 0; c < stages; c++) for (const [s, u, n, out] of p.branches) {
            if (!keep.has(s)) continue;
            const y1 = small ? yl(s) : yl(s), y2 = yr(n), t = small ? 0.45 : 0.2;
            g.append(svg("line", {x1: x(c), y1, x2: x(c + 1), y2, class: `branch u${u}`}, svg("title", {}, `state ${name(s)}, bit ${u}: sends ${out}, goes to ${name(n)}`)));
            if (c === 0 && (p.inputs ?? 2) <= 2) g.append(svg("text", {x: x(0) + colw * t + 8, y: y1 + (y2 - y1) * t - 3, class: "ll mid"}, out));
        }
        for (let c = 0; c <= stages; c++) for (const s of c === stages || small && c > 0 ? right : left) g.append(svg("circle", {cx: x(c), cy: c === 0 || small ? (c === 0 ? yl(s) : yr(s)) : yr(s), r: 4, class: "dot", fill: "var(--text-muted)"}));
        for (const s of left) g.append(svg("text", {x: lx - 10, y: yl(s) + 3, class: "yl"}, name(s)));
        if (!small) for (const s of right) g.append(svg("text", {x: x(1) + 10, y: yr(s) + 3, class: "ll"}, name(s)));
        g.append(svg("text", {x: 10, y: top0 + height / 2, class: "name", transform: `rotate(-90 10 ${top0 + height / 2})`}, "state (the last bits in)"),
            svg("text", {x: x(0), y: 14, class: "name"}, "now"), svg("text", {x: x(1) - (small ? 0 : 20), y: 14, class: "name"}, "after one more bit"),
            ...Array.from({length: p.inputs ?? 2}, (_, u) => [svg("line", {x1: lx + u * 120, x2: lx + u * 120 + 30, y1: h - 8, y2: h - 8, class: `branch u${u}`}), svg("text", {x: lx + u * 120 + 36, y: h - 5, class: "ll"}, p.inputs > 2 ? `input ${u}` : `next bit ${u}`)]).flat(),
            svg("text", {x: lx + (p.inputs ?? 2) * 120 + 10, y: h - 5, class: "ll"}, p.inputs > 2 ? "(hover a line for what is sent)" : "(numbers: what is sent)"));
        return g;
    }

    // the fields of a header or frame laid out to scale: one strip a part, each field as wide as its bits (one of no fixed width is drawn narrow, with a ?)
    function field_strips(fields) {
        const out = [];
        for (const part of [...new Set(fields.map(f => f.part))]) {
            const mine = fields.filter(f => f.part === part), known = mine.reduce((n, f) => n + (/^\d+$/.test(f.bits ?? "") ? +f.bits : 0), 0), loose = mine.filter(f => !/^\d+$/.test(f.bits ?? "")).length;
            const w = 700, left = 14, right = 14, width = w - left - right, unit = width / Math.max(1, known + loose * Math.max(4, known / 20)), gap = 1;
            const g = svg("svg", {viewBox: `0 0 ${w} 118`, class: "prof-plot curve"});
            if (!loose) for (const v of ticks(0, known, 8)) g.append(svg("line", {x1: left + v * unit, x2: left + v * unit, y1: 10, y2: 52, class: "tick"}), svg("text", {x: left + v * unit, y: 64}, String(v)));
            let x = left, bits = 0;
            mine.forEach((f, i) => {
                const fixed = /^\d+$/.test(f.bits ?? ""), n = fixed ? +f.bits : Math.max(4, known / 20), wide = n * unit;
                g.append(svg("rect", {x, y: 14, width: Math.max(1, wide - gap), height: 34, class: fixed ? `seg m${i % 8}` : "cell"}, svg("title", {}, `${f.name}: ${fixed ? f.bits + " bits" : "length " + (f.bits || "varies")}${f.if ? `, when ${f.if}` : ""}`)));
                if (wide > 22) g.append(svg("text", {x: x + wide / 2, y: 35, class: "ink"}, wide > 6 * f.name.length + 8 ? f.name : fixed ? String(f.bits) : "?"));
                else g.append(svg("text", {x: x + wide / 2, y: (loose ? 62 : 78) + (i % 2) * 11, class: "ll mid"}, f.name));
                x += wide;
                bits += fixed ? n : 0;
            });
            g.append(svg("text", {x: w / 2, y: 114, class: "name"}, `bit, in the ${part}: ${known} bits${loose ? ` and ${loose} more of no fixed width` : ""}`));
            out.push(g);
        }
        return out;
    }

    // random symbols through the pulse, laid over one another two symbols long: where the eye is open is where a decision is clean
    function eye(p) {
        const w = 700, h = 230, n = p.traces[0].length, fy = v => M.top + (1 - v) / 2 * (h - M.top - M.bottom), fx = i => M.left + i / (n - 1) * (w - M.left - M.right);
        const g = chart(w, h, {xs: [0, .5, 1, 1.5, 2].map(v => [v * p.sps, String(v)]), ys: [1, .5, 0, -.5, -1].map(v => [v, String(v)]), fx, fy, xname: "symbols", yname: "amplitude"});
        for (const tr of p.traces) g.append(svg("polyline", {points: tr.map((v, i) => `${fx(i).toFixed(1)},${fy(v).toFixed(1)}`).join(" "), class: "trace"}));
        return g;
    }

    // what is on the air: the power by frequency of the signal the profile transmitted
    function spectrum(sp, baud) {
        const w = 700, h = 240, db = sp.db, lo = Math.floor(Math.min(-80, Math.min(...db)) / 20) * 20, half = sp.fs / 2, from = sp.complex ? -half : 0;
        const fx = f => M.left + (f - from) / (half - from) * (w - M.left - M.right), fy = v => M.top + -v / -lo * (h - M.top - M.bottom);
        const ys = []; for (let v = 0; v >= lo; v -= 20) ys.push([v, String(v)]);
        const g = chart(w, h, {xs: ticks(from, half, 6).map(f => [f, freq(f)]), ys, fx, fy, xname: "frequency from the center", yname: "power (dB, against the peak)"});
        g.append(svg("polyline", {points: db.map((v, i) => `${fx(from + i / (db.length - 1) * (half - from)).toFixed(1)},${fy(Math.max(v, lo)).toFixed(1)}`).join(" ")}));
        if (baud && baud / 2 < half) for (const f of sp.complex ? [-baud / 2, baud / 2] : [baud / 2]) g.append(svg("line", {x1: fx(f), x2: fx(f), y1: M.top, y2: h - M.bottom, class: "diag"}));
        return g;
    }

    // the first symbols of an OFDM frame, cell by cell over a stretch of carriers: which are data and which are known
    function cells(p) {
        const w = 700, left = 56, right = 14, width = w - left - right, cw = width / p.cells[0].length, ch = Math.min(22, 200 / p.symbols), top0 = 10, height = p.symbols * ch, h = top0 + height + 44;
        const g = svg("svg", {viewBox: `0 0 ${w} ${h + 30}`, class: "prof-plot curve"});
        p.cells.forEach((row, l) => row.forEach((c, k) => {
            if (c) g.append(svg("rect", {x: left + k * cw, y: top0 + l * ch, width: cw - 0.6, height: ch - 1, class: c === 2 ? "seg m1" : "seg m0 data"}, svg("title", {}, `${p.yname ?? "symbol"} ${l}, ${p.xname ?? "carrier"} ${p.first + k}: ${(p.legend ?? ["data", "known"])[c - 1]}`)));
        }));
        for (let l = 0; l < p.symbols; l += Math.max(1, Math.ceil(p.symbols / 8))) g.append(svg("text", {x: left - 6, y: top0 + l * ch + ch / 2 + 3, class: "yl"}, String(l)));
        for (const v of ticks(p.first, p.last, 6)) g.append(svg("line", {x1: left + (v - p.first + 0.5) * cw, x2: left + (v - p.first + 0.5) * cw, y1: top0, y2: top0 + height + 4, class: "tick"}), svg("text", {x: left + (v - p.first + 0.5) * cw, y: top0 + height + 16}, String(Math.round(v * (p.step ?? 1)))));
        g.append(svg("rect", {x: left, y: top0 + height + 40, width: 10, height: 10, class: "seg m0 data"}), svg("text", {x: left + 16, y: top0 + height + 49, class: "ll"}, (p.legend ?? ["data"])[0]),
            svg("rect", {x: left + 20 + 7 * (p.legend ?? ["data"])[0].length, y: top0 + height + 40, width: 10, height: 10, class: "seg m1"}), svg("text", {x: left + 36 + 7 * (p.legend ?? ["data"])[0].length, y: top0 + height + 49, class: "ll"}, (p.legend ?? [0, "known (pilots and signalling)"])[1]),
            svg("text", {x: 10, y: top0 + height / 2, class: "name", transform: `rotate(-90 10 ${top0 + height / 2})`}, p.yname ?? "symbol"),
            svg("text", {x: left + width / 2, y: top0 + height + 30, class: "name"}, p.xname ?? "carrier"));
        return g;
    }

    // what a frame is made of, to scale: the parts of a received message among its bits
    function frame_strip(m) {
        const parts = Object.entries(m.parts ?? {}).sort((a, b) => a[1][0] - b[1][0]), total = m.frame_bits ?? parts.reduce((n, [, [a, b]]) => Math.max(n, a + b), 0);
        if (!parts.length || !total) return null;
        const w = 700, left = 20, right = 20, width = w - left - right, h = 84, top0 = 14, x = b => left + b / total * width, out = [];
        let at = 0;
        for (const [name, [first, bits]] of parts) {
            if (first > at) out.push(["other", at, first - at]);
            out.push([name, first, bits]);
            at = first + bits;
        }
        if (at < total) out.push(["other", at, total - at]);
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot curve"});
        out.forEach(([name, first, bits], i) => {
            g.append(svg("rect", {x: x(first), y: top0, width: Math.max(1, x(first + bits) - x(first) - 1), height: 34, class: name === "other" ? "cell" : `seg m${i % 8}`}, svg("title", {}, `${name}: ${bits} bits, from bit ${first}`)));
            if (x(first + bits) - x(first) > 54) g.append(svg("text", {x: (x(first) + x(first + bits)) / 2, y: top0 + 21, class: "ink"}, `${name} ${bits}`));
        });
        for (const v of ticks(0, total, 6)) g.append(svg("line", {x1: x(v), x2: x(v), y1: top0 + 34, y2: top0 + 40, class: "axis"}), svg("text", {x: x(v), y: top0 + 52}, String(v)));
        g.append(svg("text", {x: w / 2, y: h - 4, class: "name"}, `bit, from the start of the frame (${total} in all)`));
        return g;
    }

    // when each message came, along the signal that was run: a block for each, as long as it takes to send at the profile's rate
    function when(t, baud) {
        const kinds = Object.keys(t.shown), all = kinds.flatMap((k, row) => t.shown[k].map(m => ({row, m, t0: m.time, len: baud && m.frame_bits ? m.frame_bits / baud : 0})));
        if (!all.length || all.some(a => typeof a.t0 !== "number")) return null;
        const end = Math.max(...all.map(a => a.t0 + a.len)) * 1.03 || 1, w = 700, left = 80, right = 14, width = w - left - right, row = 26, top0 = 10, h = top0 + kinds.length * row + 40;
        const unit = end < 1 ? ["ms", 1e3] : ["s", 1], x = s => left + s / end * width;
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot curve"});
        for (const v of ticks(0, end * unit[1], 6)) g.append(svg("line", {x1: x(v / unit[1]), x2: x(v / unit[1]), y1: top0, y2: top0 + kinds.length * row, class: "grid"}), svg("text", {x: x(v / unit[1]), y: top0 + kinds.length * row + 14}, String(v)));
        kinds.forEach((k, i) => g.append(svg("text", {x: left - 8, y: top0 + i * row + 17, class: "yl"}, k)));
        for (const {row: r, m, t0, len} of all) g.append(svg("rect", {x: x(t0), y: top0 + r * row + 4, width: Math.max(2, x(t0 + len) - x(t0)), height: row - 8, class: `seg m${r % 8}`, opacity: m.crc_ok === false ? 0.4 : 1},
            svg("title", {}, `${(t0 * unit[1]).toFixed(2)} ${unit[0]}${len ? `, ${(len * unit[1]).toFixed(2)} ${unit[0]} long` : ""}${m.crc_ok === false ? ", failed its check" : ""}`)));
        g.append(svg("rect", {x: left, y: top0, width, height: kinds.length * row, class: "frame"}), svg("text", {x: left + width / 2, y: h - 4, class: "name"}, `time (${unit[0]}) into the signal${baud ? "; a block is as long as the frame takes to send" : ""}`));
        return g;
    }


    // a chain of blocks, each a name and a line of what it does, in the order the data goes through them, wrapped to rows
    function blocks(items) {
        const w = 700, per = Math.min(4, items.length), bw = (w - 20 - (per - 1) * 28) / per, bh = 54, rows = Math.ceil(items.length / per), h = rows * (bh + 26) + 4;
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot curve"});
        items.forEach(([name, detail], i) => {
            const x = 10 + (i % per) * (bw + 28), y = 4 + Math.floor(i / per) * (bh + 26), cut = (t, n) => t.length > n ? `${t.slice(0, n - 1)}…` : t;
            g.append(svg("rect", {x, y, width: bw, height: bh, class: "box"}, svg("title", {}, `${name}${detail ? `: ${detail}` : ""}`)),
                svg("text", {x: x + bw / 2, y: y + 22, class: "ink2"}, cut(name, Math.floor(bw / 6.4))), svg("text", {x: x + bw / 2, y: y + 40, class: "ll mid"}, cut(detail, Math.floor(bw / 5.6))));
            if (i + 1 < items.length) g.append((i + 1) % per ? svg("line", {x1: x + bw, x2: x + bw + 26, y1: y + bh / 2, y2: y + bh / 2, class: "axis arrow"}) : svg("polyline", {points: `${x + bw / 2},${y + bh} ${x + bw / 2},${y + bh + 13} ${10 + bw / 2},${y + bh + 13} ${10 + bw / 2},${y + bh + 26}`, class: "axis arrow"}));
        });
        return g;
    }

    // a constellation: its points on the in-phase and quadrature axes, each with its bits when there are few
    function points(p) {
        const most = Math.max(...p.points.map(([a, b]) => Math.max(Math.abs(a), Math.abs(b)))) * 1.15 || 1, w = 420, h = 420, left = 52, size = w - left - 14;
        const fx = v => left + (v + most) / (2 * most) * size, fy = v => 12 + (most - v) / (2 * most) * size, tk = ticks(-most, most, 6).map(v => [v, String(+v.toPrecision(3))]);
        const g = svg("svg", {viewBox: `0 0 ${w} ${h}`, class: "prof-plot points scatter"});
        for (const [v, label] of tk) g.append(svg("line", {x1: fx(v), x2: fx(v), y1: 12, y2: 12 + size, class: v === 0 ? "axis" : "grid"}), svg("text", {x: fx(v), y: 12 + size + 14}, label),
            svg("line", {x1: left, x2: left + size, y1: fy(v), y2: fy(v), class: v === 0 ? "axis" : "grid"}), svg("text", {x: left - 6, y: fy(v) + 3, class: "yl"}, label));
        g.append(svg("rect", {x: left, y: 12, width: size, height: size, class: "frame"}), svg("text", {x: left + size / 2, y: h - 6, class: "name"}, "in-phase (I)"),
            svg("text", {x: 10, y: 12 + size / 2, class: "name", transform: `rotate(-90 10 ${12 + size / 2})`}, "quadrature (Q)"));
        for (const [re, im, label] of p.points) {
            g.append(svg("circle", {cx: fx(re), cy: fy(im), r: p.points.length > 64 ? 2 : 4}, svg("title", {}, `${label}  (${re.toPrecision(3)}, ${im.toPrecision(3)})`)));
            if (p.points.length <= 32) g.append(svg("text", {x: fx(re), y: fy(im) - 9}, label));
        }
        return g;
    }

    // lines against a shared axis: {x, series: [{name, y, x?}], xname, yname, ylim, log}. The axes are the server's, the same for every
    // definition of a kind, so that two definitions' charts can be set side by side and compared. Move over it to read each line's value;
    // a log axis (where the lowest it shows is above zero) can be turned off and on
    function lines(p) {
        const box = document.createElement("div"), read = document.createElement("p");
        box.className = "lines";
        read.className = "muted readout";
        read.textContent = "Move over the chart to read the lines.";
        const w = 700, h = 260, rows = p.series.length, can_log = p.ylim[0] > 0;
        let log = !!p.log && can_log;
        const own = s => s.x ?? p.x, all = [...new Set(p.series.flatMap(own))].sort((a, b) => a - b);
        const x0 = all[0], x1 = all[all.length - 1];
        const show = v => v === 0 ? "0" : Math.abs(v) < 0.01 || Math.abs(v) >= 1e4 ? v.toExponential(1) : String(+v.toPrecision(3));
        function draw() {
            const lo = log ? p.ylim[0] : Math.min(0, p.ylim[0]), hi = p.ylim[1], place = v => log ? Math.log10(Math.max(v, lo)) : v, a = place(lo), b = place(hi);
            const fx = v => M.left + (v - x0) / ((x1 - x0) || 1) * (w - M.left - M.right), fy = v => M.top + (b - place(v)) / ((b - a) || 1) * (h - M.top - M.bottom);
            const yt = log ? Array.from({length: Math.round(Math.log10(hi / lo)) + 1}, (_, i) => lo * 10 ** i).map(v => [v, v >= 1 ? "1" : v.toExponential(0)]) : ticks(lo, hi, 4).map(v => [v, String(v)]);
            const g = chart(w, h, {xs: ticks(x0, x1, 8).map(v => [v, String(v)]), ys: yt, fx, fy, xname: p.xname, yname: p.yname});
            g.setAttribute("viewBox", `0 0 ${w} ${h + 18 * rows}`);
            p.series.forEach((s, i) => {
                const xs = own(s), pts = xs.map((x, j) => s.y[j] == null ? null : `${fx(x).toFixed(1)},${fy(s.y[j]).toFixed(1)}`).filter(Boolean);
                g.append(svg("polyline", {points: pts.join(" "), class: `line s${i % 6}`}));
                xs.forEach((x, j) => s.y[j] != null && g.append(svg("circle", {cx: fx(x), cy: fy(s.y[j]), r: 2.5, class: `dot s${i % 6}`})));
                g.append(svg("line", {x1: M.left, x2: M.left + 24, y1: h + 6 + i * 18, y2: h + 6 + i * 18, class: `line s${i % 6}`}), svg("text", {x: M.left + 30, y: h + 10 + i * 18, class: "ll"}, s.name));
            });
            const rule = svg("line", {y1: M.top, y2: h - M.bottom, class: "hover", visibility: "hidden"});
            g.append(rule);
            g.addEventListener("pointermove", e => {
                const r = g.getBoundingClientRect(), px = (e.clientX - r.left) / r.width * w;
                if (px < M.left || px > w - M.right) return;
                const at = x0 + (px - M.left) / (w - M.left - M.right) * (x1 - x0), x = all.reduce((best, v) => Math.abs(v - at) < Math.abs(best - at) ? v : best, all[0]);
                rule.setAttribute("x1", fx(x));
                rule.setAttribute("x2", fx(x));
                rule.setAttribute("visibility", "visible");
                read.textContent = `${p.xname} ${x}: ` + p.series.map(s => { const j = own(s).indexOf(x); return j < 0 || s.y[j] == null ? null : `${s.name} ${show(s.y[j])}`; }).filter(Boolean).join("; ");
            });
            g.addEventListener("pointerleave", () => { rule.setAttribute("visibility", "hidden"); });
            return g;
        }
        let g = draw();
        box.append(g, read);
        if (can_log) {
            const label = document.createElement("label"), check = document.createElement("input");
            check.type = "checkbox";
            check.checked = log;
            check.addEventListener("change", () => { log = check.checked; const n = draw(); g.replaceWith(n); g = n; });
            label.className = "lines-log";
            label.append(check, " log scale");
            box.append(label);
        }
        return box;
    }

    return {lines, frequency_bands, svg, ticks, chart, curve, response, bars, scatter, carriers, register, ldpc, ldpc_checks, histogram, trellis, field_strips, eye, spectrum, cells, frame_strip, when, blocks, points};
})();
