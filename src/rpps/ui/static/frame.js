"use strict";
// A decoded frame laid out: its bits with each field colored where the receiver read it from (rp.profile.layout), and the
// fields beside them; hovering either lights the other. And `sheet`, the dialog it and the other questions open in.
// What came off the air is put in as text, never as HTML

const sheet = (() => {
    const box = el("dialog", undefined, "sheet"), head = el("header"), title = el("strong"), body = el("div", undefined, "sheet-body");
    head.append(title, button("✕", () => box.close()));
    head.lastChild.title = "close (Esc)";
    box.append(head, body);
    document.body.append(box);
    box.addEventListener("click", e => { if (e.target === box) box.close(); }); // (a click beside it)
    return {
        show(text, ...parts) {
            title.textContent = text;
            body.replaceChildren(...parts);
            if (!box.open) box.showModal();
            return body;
        },
        close: () => box.close(),
    };
})();

const frames = (() => {
    const COLORS = 10; // as style.css has them
    let asked = 0, message = null;

    const has = m => !!(m && (m.payload || m.frame));

    function open(m, profile) {
        message = m;
        const sent = profile ? {...m, profile} : m;
        asked += 1;
        sheet.show(title(m), el("p", "reading the frame…", "muted"));
        shell.send({type: "frame", key: asked, message: sent});
    }
    const title = m => `${m.profile ? `${m.profile} · ` : ""}${m.kind || "frame"}`;

    const said = v => v === null || v === undefined ? "" : typeof v === "number" && !Number.isInteger(v) ? String(Number(v.toPrecision(8))) : String(v);
    // a number of a few bits (the 5 of a header) is its value, 10001 = 11; a longer run that stops short of a nibble (a payload of 83 bits) is
    // read from its start, its last nibble filled with zeros
    const hex = bits => bits.length % 4 !== 0 && bits.length <= 32 ? parseInt(bits, 2).toString(16).padStart(Math.ceil(bits.length / 4), "0")
        : (bits.match(/.{1,4}/g) ?? []).map(n => parseInt(n.padEnd(4, "0"), 2).toString(16)).join("");

    function draw(layout) {
        const owner = new Array(layout.bits.length).fill(-1);
        layout.fields.forEach((f, k) => f.ranges.forEach(([a, n]) => owner.fill(k, a, a + n)));
        const out = el("div", undefined, "frame-view"), top = el("div", undefined, "frame-top");
        if (message.crc_ok === true) top.append(el("span", `✓ ${message.check || "check"} passed`, "frame-ok"));
        if (message.crc_ok === false) top.append(el("span", `✗ ${message.check || "check"} failed`, "frame-bad"));
        top.append(el("span", `${layout.bits.length} bits`, "muted"));
        if (typeof message.time === "number") top.append(el("span", `at ${message.time.toFixed(3)} s`, "muted"));
        out.append(top);
        const cells = new Map(), rows = new Map();
        const light = k => {
            out.querySelectorAll(".lit").forEach(e => e.classList.remove("lit"));
            for (const e of cells.get(k) ?? []) e.classList.add("lit");
            rows.get(k)?.classList.add("lit");
        };
        const split = el("div", undefined, "frame-split"), map = el("div", undefined, "frame-bits");
        for (const part of layout.parts) {
            const block = el("section"), head = el("h4", `${part.name} · ${part.bits} bits`);
            const grid = el("div", undefined, "frame-grid");
            for (let i = part.first; i < part.first + part.bits; i++) {
                const k = owner[i], c = el("i", layout.bits[i]);
                if ((i - part.first) % 8 === 0) c.classList.add("byte");
                if (k >= 0) {
                    c.classList.add(`c${k % COLORS}`);
                    c.addEventListener("pointerenter", () => light(k));
                    if (!cells.has(k)) cells.set(k, []);
                    cells.get(k).push(c);
                }
                c.title = `bit ${i - part.first}${k >= 0 ? ` · ${layout.fields[k].name}` : ""}`;
                grid.append(c);
            }
            block.append(head, grid, el("code", hex(layout.bits.slice(part.first, part.first + part.bits)), "frame-hex"));
            map.append(block);
        }
        split.append(map);
        if (layout.fields.length) {
            const t = el("table"), body = el("tbody"), h = el("tr"), th = el("thead");
            h.append(...["field", "value", "", "bits"].map(x => el("th", x)));
            th.append(h);
            layout.fields.forEach((f, k) => {
                const tr = el("tr"), name = el("td"), at = f.ranges.map(([a, n]) => n === 1 ? `${a}` : `${a}–${a + n - 1}`).join(", ");
                name.append(el("span", "", `swatch c${k % COLORS}`), f.name);
                tr.append(name, el("td", said(f.value)), el("td", f.label ?? "", "muted"), el("td", at, "muted"));
                tr.addEventListener("pointerenter", () => {
                    light(k);
                    cells.get(k)?.[0]?.scrollIntoView({block: "nearest"});
                });
                rows.set(k, tr);
                body.append(tr);
            });
            t.append(th, body);
            const list = el("div", undefined, "frame-fields");
            list.append(t);
            split.append(list);
        } else out.append(el("p", "Its definition names no fields for this frame: these are its parts.", "muted"));
        out.append(split);
        return out;
    }

    // a button that opens message `m`'s frame; profile: whose it is, where the message does not say
    function opener(m, profile) {
        const b = button("View frame", () => open(m, profile));
        b.className = "frame-open";
        b.title = "its bits, with each field where it was read from";
        return b;
    }

    const HEARD = {
        frame: msg => { if (msg.key === asked) sheet.show(title(message), draw(msg.layout)); },
        error: msg => { if (msg.key === asked) sheet.show(title(message), el("p", msg.text, "warning")); },
    };
    return {has, open, opener, heard: msg => HEARD[msg.type]?.(msg)};
})();
