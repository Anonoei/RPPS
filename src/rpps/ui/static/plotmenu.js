"use strict";
// The Workbench's menu of plots: every one there is, each with a sketch of it and a line on what it is for. Those the
// chain can't show yet are grayed, with what they need

const plotmenu = (() => {
    // a sketch is SVG path data in a box 48 by 28; a second string is filled
    const PLOTS = {
        spectrum: ["Spectrum", "power across the band", ["M2 24h8l4-3 3-15 3 11 4 4 4-19 3 17 4 2h11"]],
        waterfall: ["Waterfall", "the band over time", ["M2 2h44v24H2z", "M12 3h5v22h-5zM28 6h7v5h-7zM28 17h7v6h-7z"]],
        file: ["Whole file", "all of the recording, and the part read", ["M2 2h44v24H2zM2 10h44M2 17h44", "M20 3h8v6h-8zM20 18h8v7h-8z"]],
        iq: ["I/Q", "the values themselves, in order", ["M2 14q5-16 11 0t11 0t11 0t11 0", "M2 14q5 10 11 0t11 0t11 0t11 0"]],
        slicer: ["Slicer", "levels cut into bits by hand", ["M2 20h9V7h10v13h7V7h12v13h6M2 14h44"]],
        constellation: ["Constellation", "where the symbols land", ["M24 2v24M6 14h36", "M13 6h5v5h-5zM30 6h5v5h-5zM13 17h5v5h-5zM30 17h5v5h-5z"]],
        amplitude: ["Amplitude / time", "bursts, fades and gain steps", ["M2 24h9V7h11v17h7V11h10v13h7"]],
        phase: ["Phase / time", "carrier drift and phase jumps", ["M2 23l10-17v17l10-17v17l10-17v17l10-17"]],
        frequency: ["Frequency / time", "FSK levels, chirps, drift", ["M2 19h8V8h9v11h6V8h13v11h8"]],
        eye: ["Eye diagram", "symbol timing, noise and ISI", ["M2 6C16 6 32 22 46 22M2 22C16 22 32 6 46 6M2 6h44M2 22h44"]],
        analog: ["Analog demod", "FM, AM or PM audio and its tones", ["M2 14q4-12 8 0t8 0t8 0t8 0t8 0t6 0"]],
        persistence: ["Persistence", "how often each level is hit", ["M2 24h12C18 24 19 5 24 5s6 19 10 19h12M2 21h13C19 21 20 11 24 11s5 10 9 10h13"]],
        lines: ["Rate and carrier lines", "find the symbol rate or a carrier offset", ["M2 23h16V4v19h14V10v13h14"]],
        cyclic: ["Cyclic spectrum", "periodicities a signal hides", ["M2 24h10l2-18 2 18h9l2-11 2 11h8l2-6 2 6h5"]],
        ofdm: ["OFDM resource grid", "subcarriers against symbols", ["M2 2h44v24H2zM13 2v24M24 2v24M35 2v24M2 10h44M2 18h44", "M14 3h9v6h-9zM25 11h9v6h-9zM3 19h9v6H3zM36 19h9v6h-9z"]],
        bursts: ["Bursts", "every burst in time and frequency", ["M2 2v24h44", "M7 6h9v5H7zM20 16h13v5H20zM36 8h8v5h-8z"]],
        hops: ["Frequency hops", "channels, dwell and hop rate", ["M2 2v24h44", "M6 19h7v4H6zM15 6h7v4h-7zM24 14h7v4h-7zM33 3h7v4h-7z"]],
        time_plan: ["Burst time plan", "bursts folded at their frame period", ["M2 2h44v24H2zM2 10h44M2 18h44", "M6 4h10v4H6zM6 12h10v4H6zM6 20h10v4H6zM28 4h8v4h-8zM28 12h8v4h-8zM28 20h8v4h-8z"]],
        burst_stats: ["Burst statistics", "lengths, gaps and channel use", ["M2 25h44", "M6 17h7v8H6zM16 6h7v19h-7zM26 11h7v14h-7zM36 20h7v5h-7z"]],
        evm: ["EVM / time", "how far each symbol is off", ["M2 20l4-5 3 7 4-9 3 6 4-4 3 8 4-19 3 17 4-6 3 4 4-8 5 5M2 25h44"]],
        soft: ["Soft values", "how cleanly the levels separate", ["M2 25C8 25 9 5 15 5s7 20 13 20c6 0 6-20 12-20 4 0 4 20 6 20"]],
        symbol_raster: ["Symbol raster", "decisions in rows: pilots, frames", ["M2 2h44v24H2z", "M8 3h5v22H8zM21 9h5v5h-5zM31 16h5v5h-5zM39 5h5v5h-5z"]],
        impulse: ["Impulse response", "echoes and multipath", ["M2 25h44M12 25V4M24 25V16M31 25v-4M39 25v-2"]],
        sync: ["Sync word search", "where a known word is", ["M2 22h9V5v17h13V5v17h13V5v17h9"]],
        autocorrelation: ["Autocorrelation", "what repeats: a frame length, a prefix", ["M2 4v21h44M7 25V8M19 25v-9M31 25v-7M43 25v-5"]],
        columns: ["Bits by column", "constant fields, counters, payload", ["M2 25h44", "M5 7h4v18H5zM12 15h4v10h-4zM19 4h4v21h-4zM26 17h4v8h-4zM33 14h4v11h-4zM40 9h4v16h-4z"]],
        raster: ["Bit raster", "bits in rows: structure by eye", ["M2 2h44v24H2z", "M6 5h6v4H6zM18 5h9v4h-9zM6 12h6v4H6zM31 12h8v4h-8zM6 19h6v4H6zM18 19h5v4h-5z"]],
        hex: ["Hex", "the bytes and their text", ["M4 7h9M17 7h9M30 7h14M4 14h9M17 14h9M30 14h10M4 21h9M17 21h9M30 21h12"]],
        table: ["Table", "bits against fields you name", ["M2 3h44v22H2zM2 10h44M2 17h44M17 3v22M31 3v22"]],
        messages: ["Messages", "what was decoded, with its checks", ["M13 7h31M13 14h24M13 21h28", "M4 5h4v4H4zM4 12h4v4H4zM4 19h4v4H4z"]],
        timeline: ["Message timeline", "when each kind of message came", ["M2 7h44M2 14h44M2 21h44", "M8 5h4v4H8zM30 5h4v4h-4zM17 12h4v4h-4zM38 12h4v4h-4zM11 19h4v4h-4zM25 19h4v4h-4z"]],
    };
    const GROUPS = [
        ["The signal", ["spectrum", "waterfall", "file", "persistence", "iq", "amplitude", "phase", "frequency", "analog"]],
        ["Bursts", ["bursts", "hops", "time_plan", "burst_stats"]],
        ["Modulation", ["constellation", "eye", "evm", "soft", "impulse", "slicer"]],
        ["Find parameters", ["lines", "cyclic", "autocorrelation", "ofdm"]],
        ["Framing", ["raster", "symbol_raster", "sync", "columns"]],
        ["Data", ["messages", "timeline", "table", "hex"]],
    ];
    const SVG = "http://www.w3.org/2000/svg";
    function sketch([stroke, fill]) {
        const svg = document.createElementNS(SVG, "svg");
        svg.setAttribute("viewBox", "0 0 48 28");
        svg.setAttribute("aria-hidden", "true");
        for (const [d, how] of [[stroke, "stroke"], [fill, "fill"]]) {
            if (!d) continue;
            const path = document.createElementNS(SVG, "path");
            path.setAttribute("d", d);
            path.setAttribute("class", how);
            svg.append(path);
        }
        return svg;
    }
    const name = type => PLOTS[type]?.[0] ?? type;

    let box = null, gone = null;
    function close() {
        box?.remove();
        box = null;
        if (gone) { removeEventListener("pointerdown", gone, true); removeEventListener("keydown", gone, true); gone = null; }
    }
    // why(type): null, or what the plot needs before it can be shown
    function open(under, current, why, chosen) {
        close();
        box = el("div", undefined, "plotmenu");
        const find = el("input"), list = el("div", undefined, "plotmenu-list");
        find.type = "search";
        find.placeholder = "find a plot";
        box.append(find, list);
        const draw = () => {
            const words = find.value.toLowerCase().split(/\s+/).filter(Boolean);
            list.replaceChildren(...GROUPS.flatMap(([title, types]) => {
                const tiles = types.filter(t => words.every(w => `${PLOTS[t][0]} ${PLOTS[t][1]} ${t}`.toLowerCase().includes(w))).map(t => {
                    const needs = why(t), tile = button("", () => { close(); chosen(t); });
                    tile.className = `plottile${t === current ? " current" : ""}${needs ? " unable" : ""}`;
                    tile.dataset.plot = t;
                    const text = el("span");
                    text.append(el("b", PLOTS[t][0]), el("small", needs ?? PLOTS[t][1]));
                    tile.append(sketch(PLOTS[t][2]), text);
                    return tile;
                });
                return tiles.length ? [el("h4", title), ...tiles] : [];
            }));
        };
        draw();
        find.addEventListener("input", draw);
        find.addEventListener("keydown", e => { if (e.key === "Enter") list.querySelector(".plottile:not(.unable)")?.click(); });
        document.body.append(box);
        const r = under.getBoundingClientRect(), w = box.offsetWidth;
        const top = Math.min(r.bottom + 3, Math.max(4, window.innerHeight - 320));
        Object.assign(box.style, {left: `${Math.max(4, Math.min(r.left, window.innerWidth - w - 4))}px`, top: `${top}px`, maxHeight: `${window.innerHeight - top - 8}px`});
        find.focus();
        gone = e => {
            if (e.type === "keydown" ? e.key === "Escape" : !box.contains(e.target)) { e.stopPropagation(); close(); }
        };
        addEventListener("pointerdown", gone, true);
        addEventListener("keydown", gone, true);
    }
    function opener(current, why, chosen) {
        const b = button(`${name(current)} ▾`, () => open(b, current, why, chosen));
        b.className = "plot-choice";
        b.dataset.plot = current;
        b.title = PLOTS[current]?.[1] ?? "";
        return b;
    }

    return {opener, name, types: () => Object.keys(PLOTS)};
})();
