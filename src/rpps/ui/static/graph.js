"use strict";
// A profile's flow chart as it is laid out (rp.profile.chart(...).graph(), sent with the definition): `flowgraph.draw` makes
// the SVG of its parts, with a toolbar to zoom and to hide the control lines. Everything goes in as text, never as HTML

const flowgraph = (() => {
    const NS = "http://www.w3.org/2000/svg";
    const LANES = ["control", "sync", "wave", "symbol"]; // the colors the library gives the control lines, by name
    const svg = (tag, attrs = {}, ...kids) => {
        const e = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
        e.append(...kids);
        return e;
    };
    const SAID = {CHANNEL: "channel bits", DATA: "data bits", PACKETS: "messages"}; // what the library calls them, in words
    const said = v => SAID[v] ?? String(v).toLowerCase();
    const num = v => Math.round(v * 10) / 10;

    function marker(id, cls) {
        return svg("marker", {id, viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 10, markerHeight: 10, markerUnits: "userSpaceOnUse", orient: "auto"},
            svg("path", {d: "M0 0L8 4L0 8z", class: cls}));
    }

    function part(p, nodes, onpick) {
        switch (p.t) {
        case "end": return svg("g", {class: "end"},
            svg("rect", {x: p.x, y: p.y, width: p.w, height: p.h, rx: p.h / 2}),
            svg("text", {x: num(p.x + p.w / 2), y: p.y + 18, "text-anchor": "middle"}, p.text));
        case "edge": return svg("g", {},
            svg("path", {class: "edge", d: p.d, "marker-end": "url(#flow-arrow)"}),
            ...(p.label ? [svg("text", {class: "rep", x: num(p.x), y: num(p.y)}, said(p.label))] : []));
        case "band": return svg("g", {class: "band", "data-stage": p.stage},
            svg("rect", {x: p.x, y: p.y, width: p.w, height: p.h, rx: 8}),
            svg("text", {class: "rep", x: num(p.x + 8), y: num(p.y + 12)}, p.label));
        case "frame": return svg("rect", {class: "frame", x: p.x, y: p.y, width: p.w, height: p.h, rx: 10});
        case "text": return svg("text", {class: p.cls, x: num(p.x), y: num(p.y)}, p.text);
        case "control": {
            const lane = LANES.indexOf(p.color);
            return svg("path", {class: `ctl lane${lane < 0 ? 0 : lane}`, d: p.d, "marker-end": `url(#flow-c${lane < 0 ? 0 : lane})`,
                                "data-from": p.from, "data-to": p.to}, svg("title", {}, `${p.from} drives ${p.to}`));
        }
        default: { // a node
            const shape = p.branch
                ? svg("path", {class: "box", d: `M${p.x + 16} ${p.y}H${p.x + p.w - 16}L${p.x + p.w} ${p.y + p.h / 2}L${p.x + p.w - 16} ${p.y + p.h}H${p.x + 16}L${p.x} ${p.y + p.h / 2}Z`})
                : svg("rect", {class: "box", x: p.x, y: p.y, width: p.w, height: p.h, rx: 6});
            const g = svg("g", {class: "node", tabindex: 0, role: "button", "data-i": p.i, "data-id": p.id, "data-cat": p.category,
                                "aria-label": p.lines.map(l => l.text).join(", ")},
                svg("title", {}, p.about), shape,
                ...(p.branch ? [] : [svg("rect", {class: "strip", x: p.x, y: p.y, width: 5, height: p.h, rx: 2})]),
                ...p.lines.map(l => svg("text", l.end ? {class: l.cls, x: p.x + p.w - 8, y: p.y + l.dy, "text-anchor": "end"}
                                              : {class: l.cls, x: p.x + (p.branch ? 22 : 14), y: p.y + l.dy}, l.text)));
            // (a press focuses the node without the browser scrolling to it: Firefox takes an SVG element's place for the chart's corner)
            g.addEventListener("mousedown", e => { e.preventDefault(); g.focus({preventScroll: true}); });
            g.addEventListener("click", () => onpick(p));
            nodes.push([p, g]);
            return g;
        }
        }
    }

    // draw(graph, {pick(node), run: {rows, first_empty} of a Try it}) -> {box, select(i), pinned: the node chosen}; `box` is the toolbar over the scrolling chart
    function draw(graph, {pick = () => {}, controls = false, run = null} = {}) {
        const nodes = [], onpick = p => {
            select(p.i);
            pick(p);
            // (the detail takes room beside the chart: the node is kept in view once it has)
            // (moved by hand: scrollIntoView on an SVG element goes to the chart's corner in some browsers)
            requestAnimationFrame(() => reveal(nodes.find(([q]) => q.i === p.i)?.[1]));
        };
        const defs = svg("defs", {}, marker("flow-arrow", "arrow"), ...LANES.map((_, i) => marker(`flow-c${i}`, `arrow lane${i}`)));
        const art = svg("svg", {class: "flow", viewBox: `0 0 ${graph.width} ${graph.height}`, role: "group", "aria-label": "flow chart"},
            defs, ...graph.parts.map(p => part(p, nodes, onpick)));
        // what each step gave in the last run, on its box: the first that gave nothing is marked
        if (run) {
            const by = new Map(run.rows.map(r => [r.id, r]));
            for (const [p, g] of nodes) {
                const r = by.get(p.id);
                if (!r || p.branch) continue;
                const none = r.items === 0 || p.id === run.first_empty;
                g.classList.toggle("empty", none);
                if (r.items !== null) g.append(svg("text", {class: `gave${none ? " none" : ""}`, x: p.x + p.w - 8, y: p.y + p.h - 7, "text-anchor": "end"}, `${r.items.toLocaleString()} ${r.unit}`));
            }
        }
        const reveal = g => {
            if (!g) return;
            const a = g.getBoundingClientRect(), b = scroll.getBoundingClientRect(), pad = 8;
            const into = (lo, hi, from, to) => lo < from + pad ? lo - from - pad : hi > to - pad ? Math.min(hi - to + pad, lo - from - pad) : 0;
            scroll.scrollLeft += into(a.left, a.right, b.left, b.right);
            scroll.scrollTop += into(a.top, a.bottom, b.top, b.bottom);
        };
        const scroll = el("div", undefined, "flow-scroll"), bar = el("div", undefined, "flow-bar"), box = el("div", undefined, "flow-box");
        let zoom = 1, fit = false, chosen = null;
        const size = () => {
            if (fit) { art.removeAttribute("width"); art.removeAttribute("height"); art.style.width = "100%"; art.style.maxWidth = `${graph.width}px`; }
            else { art.style.width = art.style.maxWidth = ""; art.setAttribute("width", num(graph.width * zoom)); art.setAttribute("height", num(graph.height * zoom)); }
            fit_button.classList.toggle("chosen", fit);
        };
        const fit_button = button("Fit", () => { fit = true; zoom = 1; size(); scroll.scrollLeft = scroll.scrollTop = 0; });
        fit_button.title = "scale the chart to the width of the page";
        // zoom by a factor about a point of the pane (its middle, without one): the point under it stays where it is
        function zoom_by(f, px = scroll.clientWidth / 2, py = scroll.clientHeight / 2) {
            const was = fit ? art.getBoundingClientRect().width / graph.width : zoom, to = Math.min(4, Math.max(0.25, was * f));
            const x = (scroll.scrollLeft + px) / was, y = (scroll.scrollTop + py) / was;
            fit = false;
            zoom = to;
            size();
            scroll.scrollLeft = x * to - px;
            scroll.scrollTop = y * to - py;
        }
        const step = f => () => zoom_by(f);
        const out = button("−", step(1 / 1.25)), more = button("+", step(1.25));
        out.title = "zoom out (Ctrl and the wheel, or − and + with a step chosen)"; more.title = "zoom in";
        const lines = el("label", undefined, "flow-lines"), lines_on = el("input");
        lines_on.type = "checkbox"; lines_on.checked = controls;
        lines.append(lines_on, " every control line");
        lines.title = "the dashed lines: a step whose fields set another step's parameters (a step you choose shows its own)";
        lines_on.addEventListener("change", () => box.classList.toggle("no-controls", !lines_on.checked));
        box.classList.toggle("no-controls", !controls);
        bar.append(out, more, fit_button, lines);
        const count = nodes.filter(([p]) => !p.branch).length;
        const forks = graph.parts.filter(p => p.t === "frame").length;
        bar.append(el("small", `${count} steps. Ctrl and the wheel zoom, a drag moves` + (forks ? `, ${forks} branches` : ""), "muted"));
        scroll.append(art);
        scroll.tabIndex = -1;
        // the pane is as wide as the chart is drawn at 1:1, however it is zoomed: zooming moves nothing beside it
        box.style.flexBasis = `${graph.width + 14}px`;
        // Ctrl (or a pinch) and the wheel zoom about the pointer; a drag on the background moves the chart
        scroll.addEventListener("wheel", e => {
            if (!(e.ctrlKey || e.metaKey)) return;
            e.preventDefault();
            const at = scroll.getBoundingClientRect();
            zoom_by(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0025)), e.clientX - at.left, e.clientY - at.top);
        }, {passive: false});
        let drag = null;
        scroll.addEventListener("pointerdown", e => {
            if (e.button !== 0 || e.target.closest(".node")) return;
            drag = {x: e.clientX, y: e.clientY, left: scroll.scrollLeft, top: scroll.scrollTop, moved: false};
        });
        scroll.addEventListener("pointermove", e => {
            if (!drag) return;
            if (!e.buttons) { drop(); return; } // (the button was let go outside the pane: the drag is over)
            const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
            if (!drag.moved && Math.hypot(dx, dy) < 4) return;
            if (!drag.moved) { drag.moved = true; scroll.setPointerCapture(e.pointerId); scroll.classList.add("panning"); }
            scroll.scrollLeft = drag.left - dx;
            scroll.scrollTop = drag.top - dy;
        });
        const drop = () => { drag = null; scroll.classList.remove("panning"); };
        scroll.addEventListener("pointerup", drop);
        scroll.addEventListener("pointercancel", drop);
        box.append(bar, scroll);
        size();
        // the chart opens on its trunk (a wide one, with many branches, has it in the middle)
        const trunk = graph.parts.find(p => p.t === "end");
        const middle = () => { if (trunk && !fit) scroll.scrollLeft = (trunk.x + trunk.w / 2) * zoom - scroll.clientWidth / 2; };
        new ResizeObserver((_, watch) => { if (scroll.clientWidth) { middle(); watch.disconnect(); } }).observe(scroll);

        function select(i) {
            chosen = i;
            for (const [p, g] of nodes) g.classList.toggle("chosen", p.i === i);
            art.classList.toggle("picked", i !== null);
            const at = nodes.find(([p]) => p.i === i)?.[0];
            for (const c of art.querySelectorAll(".ctl")) c.classList.toggle("lit", !!at && (c.dataset.from === at.id || c.dataset.to === at.id));
        }
        // the arrows move along the chart, Enter chooses (the nodes are in the order they are read)
        art.addEventListener("keydown", e => {
            const at = e.target.dataset?.i;
            if (at === undefined) return;
            if (e.key === "+" || e.key === "=" || e.key === "-" || e.key === "0") {
                e.preventDefault();
                if (e.key === "0") { fit = true; zoom = 1; size(); scroll.scrollLeft = scroll.scrollTop = 0; } else zoom_by(e.key === "-" ? 1 / 1.25 : 1.25);
                return;
            }
            const to = {ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1}[e.key];
            if (to) {
                e.preventDefault();
                nodes.find(([p]) => p.i === +at + to)?.[1].focus({preventScroll: true});
                reveal(nodes.find(([p]) => p.i === +at + to)?.[1]);
            } else if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                nodes.find(([p]) => p.i === +at)?.[1].dispatchEvent(new Event("click"));
            }
        });
        // a node lights the control lines that go to or from it while it is pointed at
        art.addEventListener("pointerover", e => {
            const node = e.target.closest?.(".node");
            if (!node || chosen !== null) return;
            for (const c of art.querySelectorAll(".ctl")) c.classList.toggle("lit", c.dataset.from === node.dataset.id || c.dataset.to === node.dataset.id);
        });
        art.addEventListener("pointerout", e => {
            if (chosen === null && e.target.closest?.(".node")) for (const c of art.querySelectorAll(".ctl.lit")) c.classList.remove("lit");
        });
        return {box, select, nodes: () => nodes.map(([p]) => p)};
    }

    return {draw};
})();
