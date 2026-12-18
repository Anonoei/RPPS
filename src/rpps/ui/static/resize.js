"use strict";
// The page's own parts, resized: a handle on the edge between a part and what is beside or under it. A size set is kept
// (localStorage "sizes"); a double click on the handle gives it back to the style sheet. Not on a narrow screen, where the
// parts are stacked (style.css)

(() => {
    const LEAST = 60; // [px]
    const SHUT = 110; // [px] a part that collapses, dragged narrower than this, is shut
    // part: what is resized; axis; after: the handle follows the part (it grows rightward or downward), else it comes before;
    // shuts: it collapses, by the button on the handle or by dragging it closed; inside: the handle is in the part, at its edge
    const PARTS = [
        {part: "#view-monitor .side", axis: "x", after: true, shuts: true},
        {part: "#view-monitor .right-panel", axis: "x", after: false, shuts: true},
        {part: "#spectrum", axis: "y", after: true},
        {part: "#map", axis: "y", after: true},
        {part: "#detail", axis: "y", after: true},
        {part: "#view-workbench .side", axis: "x", after: true, shuts: true},
        {part: "#next-panel", axis: "y", after: false},
        {part: "#gen-col-message", axis: "x", after: true},
        {part: "#gen-col-send", axis: "x", after: false},
        {part: "#prof-side", axis: "x", after: true, shuts: true},
        {part: "dialog.drawer", axis: "x", after: false, inside: true},
    ];
    let sizes = {};
    try { sizes = JSON.parse(localStorage.getItem("sizes")) || {}; } catch { sizes = {}; }
    const keep = () => localStorage.setItem("sizes", JSON.stringify(sizes));

    function give(node, key, axis, px) { // px: a size, 0 shut, null the style sheet's
        delete node.dataset.sized;
        delete node.dataset.shut;
        node.style.removeProperty("--size");
        if (px === null) { delete sizes[key]; return; }
        sizes[key] = Math.round(px);
        if (px === 0) { node.dataset.shut = ""; return; }
        node.dataset.sized = axis;
        node.style.setProperty("--size", `${Math.round(px)}px`);
    }
    function settle() {
        keep();
        window.dispatchEvent(new Event("resize")); // (what is drawn to fit is drawn again)
    }
    function handle(node, key, {axis, after, shuts, inside}) {
        const h = el("div", undefined, `resizer ${axis}${inside ? " inside" : ""}`), along = axis === "x" ? "width" : "height";
        h.title = "drag to resize, double-click for the usual size";
        h.setAttribute("role", "separator");
        let fold = null, open_at = null; // open_at: the size it had before it was shut
        const show = () => {
            if (!fold) return;
            const shut = "shut" in node.dataset;
            fold.textContent = after === shut ? "›" : "‹";
            fold.title = shut ? "show this panel" : "hide this panel";
            fold.setAttribute("aria-expanded", !shut);
            h.classList.toggle("shut", shut);
        };
        if (shuts) {
            fold = el("button", undefined, "resizer-fold");
            fold.type = "button";
            fold.addEventListener("pointerdown", e => e.stopPropagation());
            fold.addEventListener("dblclick", e => e.stopPropagation());
            fold.addEventListener("click", () => {
                if ("shut" in node.dataset) give(node, key, axis, open_at);
                else { open_at = sizes[key] || null; give(node, key, axis, 0); }
                show();
                settle();
            });
            h.append(fold);
        }
        h.addEventListener("pointerdown", down => {
            if (down.button !== 0 || "shut" in node.dataset) return;
            down.preventDefault();
            h.setPointerCapture(down.pointerId);
            h.classList.add("active");
            const was = node.getBoundingClientRect()[along], from = axis === "x" ? down.clientX : down.clientY;
            const most = (inside ? window.innerWidth : node.parentElement.getBoundingClientRect()[along]) - LEAST;
            open_at = sizes[key] || null;
            const move = e => {
                const px = was + ((axis === "x" ? e.clientX : e.clientY) - from) * (after ? 1 : -1);
                give(node, key, axis, shuts && px < SHUT ? 0 : Math.min(Math.max(px, LEAST), most));
                show();
            };
            h.addEventListener("pointermove", move);
            h.addEventListener("lostpointercapture", () => {
                h.removeEventListener("pointermove", move);
                h.classList.remove("active");
                settle();
            }, {once: true});
        });
        h.addEventListener("dblclick", () => {
            give(node, key, axis, null);
            show();
            settle();
        });
        if (inside) node.prepend(h);
        else node[after ? "after" : "before"](h);
        show();
    }
    for (const of of PARTS) {
        const node = document.querySelector(of.part);
        if (!node) continue;
        const had = sizes[of.part];
        if (Number.isFinite(had) && (had > 0 || (had === 0 && of.shuts))) give(node, of.part, of.axis, had);
        node.dataset.resizes = of.inside ? "inside" : of.after ? "after" : "before";
        handle(node, of.part, of);
    }
})();
