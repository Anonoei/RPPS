"use strict";
// Boxes laid out as an editor lays out its groups: a tree of splits, each child its share of the length, a gutter between
// two to drag. A box is moved by its grip: dropped near an edge of another it splits it that way, in the middle they change
// places. The boxes are the caller's and are only moved, never made again, so what is drawn in them stays
//
//   const d = dock(container, {items: () => things with a .box, changed: () => keep it})
//   d.render();  d.add(thing);  d.grip(thing), d.maximizer(thing) for its bar;  d.saved() / d.restore(saved, across)

function dock(container, {items, changed}) {
    const LEAST = 80;  // [px] a box is not dragged smaller
    const EDGE = 0.28; // of a box's side: nearer an edge than this splits, further in swaps
    let tree = null;   // a thing, or {split: "row" | "column", kids: [...], sizes: [...]}
    let full = null;   // the thing that fills the dock for now

    const is_split = node => !!node?.split;
    const leaves = node => node === null ? [] : is_split(node) ? node.kids.flatMap(leaves) : [node];

    // no split of one, none inside another of its own direction, none of what is gone
    function tidy(node, here) {
        if (!is_split(node)) return here.has(node) ? node : null;
        const kids = [], sizes = [];
        node.kids.forEach((kid, i) => {
            const k = tidy(kid, here);
            if (k === null) return;
            if (is_split(k) && k.split === node.split) {
                const sum = k.sizes.reduce((a, b) => a + b, 0);
                kids.push(...k.kids);
                sizes.push(...k.sizes.map(s => s * node.sizes[i] / sum));
            } else {
                kids.push(k);
                sizes.push(node.sizes[i]);
            }
        });
        if (kids.length < 2) return kids[0] ?? null;
        node.kids = kids;
        node.sizes = sizes;
        return node;
    }
    const without = thing => tidy(tree, new Set(leaves(tree).filter(t => t !== thing)));
    function replaced(node, from, to) {
        if (node === from) return to;
        if (is_split(node)) node.kids = node.kids.map(k => replaced(k, from, to));
        return node;
    }

    const SIDES = {left: ["row", true], right: ["row", false], above: ["column", true], below: ["column", false]};
    function put(thing, target, side) {
        const [split, first] = SIDES[side];
        tree = replaced(tree, target, {split, kids: first ? [thing, target] : [target, thing], sizes: [1, 1]});
    }
    const MOVES = {
        swap(thing, target) {
            const hole = {};
            tree = replaced(replaced(replaced(tree, thing, hole), target, thing), hole, target);
        },
        ...Object.fromEntries(Object.keys(SIDES).map(side => [side, (thing, target) => {
            tree = without(thing);
            put(thing, target, side);
        }])),
    };

    function make(node) {
        if (!is_split(node)) return node.box;
        const box = el("div", undefined, `dock-split ${node.split}`);
        node.kids.forEach((kid, i) => {
            if (i) box.append(gutter(box, node, i));
            const holder = el("div", undefined, "dock-kid");
            holder.style.flexGrow = node.sizes[i];
            holder.append(make(kid));
            box.append(holder);
        });
        return box;
    }
    function render() {
        const here = new Set(items());
        tree = tidy(tree, here);
        const had = new Set(leaves(tree));
        for (const thing of here) if (!had.has(thing)) add_to_tree(thing);
        if (!here.has(full)) full = null;
        const shown = full ?? tree;
        container.replaceChildren(...(shown === null ? [] : [make(shown)]));
        container.classList.toggle("dock-one", here.size < 2);
    }
    function add_to_tree(thing) {
        if (tree === null) { tree = thing; return; }
        // (beside the largest there is, the way it is longest)
        const area = t => { const r = t.box?.getBoundingClientRect(); return r ? r.width * r.height : 0; };
        const target = leaves(tree).reduce((a, b) => area(b) > area(a) ? b : a);
        const r = target.box?.getBoundingClientRect();
        put(thing, target, r && r.width > 1.6 * r.height ? "right" : "below");
        tree = tidy(tree, new Set(leaves(tree)));
    }

    function gutter(box, node, i) {
        const g = el("div", undefined, `dock-gutter ${node.split}`), across = node.split === "row";
        g.title = "drag to resize, double-click to share equally";
        g.addEventListener("pointerdown", down => {
            if (down.button !== 0) return;
            down.preventDefault();
            g.setPointerCapture(down.pointerId);
            g.classList.add("active");
            const kids = [...box.children].filter(k => k.classList.contains("dock-kid"));
            const lengths = kids.map(k => k.getBoundingClientRect()[across ? "width" : "height"]);
            const from = across ? down.clientX : down.clientY, total = lengths[i - 1] + lengths[i];
            const least = Math.min(LEAST, total / 2), share = node.sizes[i - 1] + node.sizes[i];
            const move = e => {
                const a = Math.min(Math.max(lengths[i - 1] + (across ? e.clientX : e.clientY) - from, least), total - least);
                node.sizes[i - 1] = share * a / total;
                node.sizes[i] = share - node.sizes[i - 1];
                kids[i - 1].style.flexGrow = node.sizes[i - 1];
                kids[i].style.flexGrow = node.sizes[i];
            };
            const done = () => {
                g.removeEventListener("pointermove", move);
                g.classList.remove("active");
                changed();
            };
            g.addEventListener("pointermove", move);
            g.addEventListener("lostpointercapture", done, {once: true});
        });
        g.addEventListener("dblclick", () => {
            node.sizes = node.kids.map(() => 1);
            render();
            changed();
        });
        return g;
    }

    function place(thing, x, y) {
        for (const target of items()) {
            if (target === thing || !target.box.isConnected) continue;
            const r = target.box.getBoundingClientRect();
            if (x < r.left || x > r.right || y < r.top || y > r.bottom) continue;
            const fx = (x - r.left) / r.width, fy = (y - r.top) / r.height;
            const far = {left: fx, right: 1 - fx, above: fy, below: 1 - fy};
            const side = Object.keys(far).reduce((a, b) => far[a] <= far[b] ? a : b);
            return {target, how: far[side] < EDGE ? side : "swap"};
        }
        return null;
    }
    const clear = () => { for (const t of items()) delete t.box.dataset.drop; };
    function grip(thing) {
        const g = el("span", "⠿", "dock-grip");
        g.title = "drag to move this view: to an edge of another to split it, to its middle to change places";
        g.addEventListener("pointerdown", down => {
            if (down.button !== 0 || full !== null) return;
            down.preventDefault();
            g.setPointerCapture(down.pointerId);
            thing.box.classList.add("dock-moving");
            let at = null;
            const move = e => {
                at = place(thing, e.clientX, e.clientY);
                clear();
                if (at) at.target.box.dataset.drop = at.how;
            };
            const key = e => {
                if (e.key !== "Escape") return;
                e.stopPropagation();
                at = null;
                g.releasePointerCapture(down.pointerId);
            };
            const up = () => { g.dataset.dropped = "1"; };
            const done = () => {
                g.removeEventListener("pointermove", move);
                g.removeEventListener("pointerup", up);
                document.removeEventListener("keydown", key, true);
                thing.box.classList.remove("dock-moving");
                clear();
                if (at && g.dataset.dropped) {
                    MOVES[at.how](thing, at.target);
                    render();
                    changed();
                }
                delete g.dataset.dropped;
            };
            g.addEventListener("pointermove", move);
            g.addEventListener("pointerup", up, {once: true});
            g.addEventListener("lostpointercapture", done, {once: true});
            document.addEventListener("keydown", key, true);
        });
        return g;
    }
    function maximizer(thing) {
        const b = button(full === thing ? "⤡" : "⤢", () => {
            full = full === thing ? null : thing;
            b.textContent = full === thing ? "⤡" : "⤢";
            render();
        });
        b.className = "dock-max";
        b.title = "fill the space with this view (again: back)";
        return b;
    }

    // as it is kept: the things by their place in items()
    function saved() {
        const all = items(), out = node => is_split(node) ? {split: node.split, sizes: node.sizes.map(s => Math.round(s * 1000) / 1000), kids: node.kids.map(out)} : all.indexOf(node);
        return tree === null ? null : out(tidy(tree, new Set(all)));
    }
    function restore(kept, across) {
        const all = items(), SPLITS = new Set(["row", "column"]);
        const read = node => {
            if (Number.isInteger(node)) return all[node] ?? null;
            if (!node || !SPLITS.has(node.split) || !Array.isArray(node.kids)) return null;
            const kids = node.kids.map(read), sizes = kids.map((_, i) => Number(node.sizes?.[i]) > 0 ? Number(node.sizes[i]) : 1);
            return {split: node.split, kids, sizes};
        };
        full = null;
        tree = read(kept);
        if (tree === null && all.length) tree = {split: across ? "row" : "column", kids: [...all], sizes: all.map(() => 1)};
        const seen = new Set();
        const once = node => {
            if (is_split(node)) node.kids = node.kids.map(once);
            else if (node !== null) { if (seen.has(node)) return null; seen.add(node); }
            return node;
        };
        tree = tidy(once(tree), new Set(all));
    }

    function beside(thing, target, side) {
        full = null;
        put(thing, target, side);
        tree = tidy(tree, new Set(leaves(tree)));
    }

    return {render, grip, maximizer, saved, restore, beside, add: thing => { full = null; add_to_tree(thing); }};
}
