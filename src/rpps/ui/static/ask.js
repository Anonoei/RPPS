"use strict";
// Questions the page asks in its own dialog, in place of the browser's confirm and prompt (which look like another
// program, and say nothing the page could)
const asking = (() => {
    function sheet(title, build) {
        return new Promise(resolve => {
            const box = document.createElement("dialog"), form = document.createElement("form");
            box.className = "sheet asking";
            box.setAttribute("aria-label", title);
            form.method = "dialog";
            form.className = "ask";
            const h = document.createElement("h4");
            h.textContent = title;
            form.append(h);
            const done = build(form, answer => { box.dataset.answer = "1"; box.close(); resolve(answer); });
            box.addEventListener("close", () => { box.remove(); if (!box.dataset.answer) resolve(done()); });
            box.append(form);
            document.body.append(box);
            box.showModal();
            box.querySelector("[autofocus]")?.focus();
        });
    }
    const buttons = (form, ok, danger, finish, answer) => {
        const row = document.createElement("div"), yes = document.createElement("button"), no = document.createElement("button");
        row.className = "actions";
        yes.type = "button"; yes.textContent = ok; yes.className = danger ? "danger" : "primary"; yes.setAttribute("autofocus", "");
        no.type = "button"; no.textContent = "Cancel";
        yes.addEventListener("click", () => finish(answer()));
        no.addEventListener("click", () => finish(null));
        row.append(yes, no);
        form.append(row);
    };
    // sure({title, text, ok, danger}): true if it was said yes to
    const sure = ({title, text, ok = "OK", danger = false}) => sheet(title, (form, finish) => {
        const p = document.createElement("p");
        p.textContent = text;
        form.append(p);
        buttons(form, ok, danger, v => finish(v === true), () => true);
        return () => false;
    });
    // ask({title, label, value, ok}): the text typed, or null if it was not
    const ask = ({title, label, value = "", ok = "OK"}) => sheet(title, (form, finish) => {
        const l = document.createElement("label"), input = document.createElement("input");
        l.textContent = label;
        input.value = value;
        l.append(input);
        form.append(l);
        form.addEventListener("submit", e => { e.preventDefault(); finish(input.value); });
        buttons(form, ok, false, finish, () => input.value);
        input.setAttribute("autofocus", "");
        return () => null;
    });
    return {sure, ask};
})();
