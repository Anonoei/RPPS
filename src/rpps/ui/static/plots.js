"use strict";
// What the views' plots share: the waterfall's colours as pixels, a share of an axis zoomed and moved, and what is
// under the pointer said beside it
const plotting = (() => {
    const NARROWEST = 1 / 64; // the narrowest share of the band zoomed to (the server's, settings.plots.ZOOM)

    let shades = null; // the waterfall's colours as an image's pixels, little end first
    const SHADES = () => shades ??= Uint32Array.from({length: 256}, (_, v) => {
        const [r, g, b] = shell.shade(v);
        return (255 << 24 | b << 16 | g << 8 | r) >>> 0;
    });

    // a byte a cell, row after row, drawn over (0, 0, w, h)
    const small = document.createElement("canvas");
    function image(g, cells, bins, rows, w, h) {
        small.width = bins;
        small.height = rows;
        const pixels = new ImageData(bins, rows), out = new Uint32Array(pixels.data.buffer), shade = SHADES();
        for (let i = 0; i < out.length; i++) out[i] = shade[cells[i]];
        small.getContext("2d").putImageData(pixels, 0, 0);
        g.imageSmoothingEnabled = false;
        g.drawImage(small, 0, 0, w, h);
    }

    // a share [lo, hi] of 0..1 grown by `grow` about the share `at` of what it shows, or moved by a share of itself
    function held(lo, wide) {
        wide = Math.min(1, Math.max(NARROWEST, wide));
        lo = Math.min(1 - wide, Math.max(0, lo));
        return [lo, lo + wide];
    }
    const zoomed = ([lo, hi], at, grow) => {
        const wide = Math.min(1, Math.max(NARROWEST, (hi - lo) * grow));
        return held(lo + at * (hi - lo - wide), wide);
    };
    const panned = ([lo, hi], by) => held(lo + by * (hi - lo), hi - lo);
    const whole = band => !band || band[1] - band[0] > 0.999;

    // ---- the readout: one box by the pointer
    let box = null;
    function hide() { if (box) box.hidden = true; }
    function show(text, x, y) {
        if (!text) { hide(); return; }
        if (!box) {
            box = Object.assign(document.createElement("div"), {id: "readout"});
            document.body.append(box);
        }
        box.textContent = text;
        box.hidden = false;
        const {offsetWidth: w, offsetHeight: h} = box;
        box.style.left = `${x + 14 + w > window.innerWidth ? x - 10 - w : x + 14}px`;
        box.style.top = `${Math.max(2, y + 16 + h > window.innerHeight ? y - 10 - h : y + 16)}px`;
    }
    // said(x, y, event): x and y as shares of the element -> the words, or null
    function readout(element, said) {
        element.addEventListener("pointermove", e => {
            if (e.target.closest?.(".boxmenu, .context")) { hide(); return; } // (not over a menu)
            const r = element.getBoundingClientRect();
            show(said((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, e), e.clientX, e.clientY);
        });
        element.addEventListener("pointerleave", hide);
    }

    // a list walked with the arrows, its rows chosen with Enter or the space bar
    function keys(row, choose = () => row.click()) {
        row.tabIndex = 0;
        row.addEventListener("keydown", e => {
            if (e.target !== row) return;
            if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose(); return; }
            if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
            e.preventDefault();
            let next = row;
            do next = e.key === "ArrowUp" ? next.previousElementSibling : next.nextElementSibling;
            while (next && next.tabIndex !== 0);
            next?.focus();
        });
    }

    const duration = s => Math.abs(s) < 1e-12 ? "0 s" : Math.abs(s) < 1e-3 ? `${Number((s * 1e6).toPrecision(3))} µs`
        : Math.abs(s) < 1 ? `${Number((s * 1e3).toPrecision(4))} ms` : `${Number(s.toPrecision(4))} s`;

    return {image, zoomed, panned, whole, readout, hide, keys, duration};
})();
