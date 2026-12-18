"use strict";
// Ctrl+K: one box to get anywhere by name: a view, a profile, a definition, a recording, an earlier run

const palette = (() => {
    const SHOWN = 40;
    const box = el("dialog", undefined, "palette"), input = el("input"), list = el("ul");
    input.type = "search";
    input.placeholder = "Go to a profile, definition, recording, run…";
    input.setAttribute("aria-label", "search");
    box.append(input, list);
    document.body.append(box);
    let items = [], at = 0;

    const view = (name, label) => ({kind: "view", text: label, go: () => shell.go(name)});
    function everything() {
        const {profiles, definitions} = shell.part("profiles").index(), work = shell.work();
        return [
            view("monitor", "Monitor"), view("workbench", "Workbench"), view("generator", "Generator"), view("profiles", "Profiles"),
            ...profiles.map(p => ({kind: "profile", text: p.name, about: p.about, more: `${p.standard} ${p.tags.join(" ")}`, go: () => shell.part("profiles").about(p.name)})),
            ...(work.captures ?? []).map(name => ({kind: "recording", text: name, about: "open in the Workbench", go: () => { shell.go("workbench"); shell.send({type: "take", recording: name}); }})),
            ...(work.runs ?? []).map(name => ({kind: "run", text: work.labels?.[name] ?? name, about: "show in the Monitor", go: () => { shell.go("monitor"); shell.send({type: "run", name}); }})),
            ...definitions.map(ref => ({kind: "definition", text: ref, go: () => shell.part("profiles").definition(ref)})),
        ];
    }

    function list_them() {
        const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
        const hit = x => `${x.kind} ${x.text} ${x.about ?? ""} ${x.more ?? ""}`.toLowerCase();
        const named = x => words.filter(w => x.text.toLowerCase().includes(w)).length;
        items = everything().filter(x => words.every(w => hit(x).includes(w)));
        if (words.length) items.sort((a, b) => named(b) - named(a));
        items = items.slice(0, SHOWN);
        at = Math.min(at, Math.max(0, items.length - 1));
        list.replaceChildren(...items.map((x, i) => {
            const li = el("li"), b = button("", () => take(x));
            b.append(el("span", x.kind, "kind"), el("b", x.text), el("small", x.about ?? "", "muted"));
            b.classList.toggle("chosen", i === at);
            b.dataset.kind = x.kind;
            b.addEventListener("pointermove", () => { at = i; mark(); });
            li.append(b);
            return li;
        }));
        if (!items.length) list.append(el("li", "nothing by that name", "muted none"));
    }
    function mark() {
        [...list.querySelectorAll("button")].forEach((b, i) => b.classList.toggle("chosen", i === at));
        list.querySelector(".chosen")?.scrollIntoView({block: "nearest"});
    }
    function take(x) {
        box.close();
        x.go();
    }
    function open() {
        if (box.open) return;
        shell.part("profiles").load();
        input.value = "";
        at = 0;
        list_them();
        box.showModal();
        input.focus();
    }
    const step = by => { if (items.length) { at = (at + by + items.length) % items.length; mark(); } };
    const KEYS = {ArrowDown: () => step(1), ArrowUp: () => step(-1), Enter: () => { if (items[at]) take(items[at]); }, Escape: () => box.close()}; // (a search box would clear itself first)
    input.addEventListener("input", () => { at = 0; list_them(); });
    input.addEventListener("keydown", e => {
        if (!KEYS[e.key] || e.isComposing) return;
        e.preventDefault();
        KEYS[e.key]();
    });
    box.addEventListener("click", e => { if (e.target === box) box.close(); });
    document.addEventListener("keydown", e => {
        if (e.key.toLowerCase() !== "k" || !(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey) return;
        e.preventDefault();
        if (box.open) box.close(); else open();
    });
    $("search-all").addEventListener("click", open);
    return {refresh: () => { if (box.open) list_them(); }};
})();
