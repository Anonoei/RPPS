"use strict";
// The settings of a step as a form, and the units its numbers are said in. Nothing here knows the workbench: the form is
// built from what the server says a step takes (`forms`), and hands the settings back

const stepform = (() => {
    const LIST = 12; // choices past this are typed with a list; settings past this have a finder
    const UNITS = new Set(["Hz", "s", "dB", "ms", "samples", "symbols", "bits", "degrees", "baud", "Bd"]);
    const BRACKETS = /\s*\[[^\]]+\]/;

    // ---- a number with its unit
    const scaled = (v, unit) => {
        const [scale, prefix] = Math.abs(v) >= 1e9 ? [1e9, "G"] : Math.abs(v) >= 1e6 ? [1e6, "M"] : Math.abs(v) >= 1e3 ? [1e3, "k"] : [1, ""];
        return `${Number((v / scale).toPrecision(5))} ${prefix}${unit}`;
    };
    const seconds = v => Math.abs(v) < 1e-3 ? `${Number((v * 1e6).toPrecision(4))} µs`
        : Math.abs(v) < 1 ? `${Number((v * 1e3).toPrecision(4))} ms` : `${Number(v.toPrecision(4))} s`;
    // the unit a setting's title or help puts in brackets ("cutoff [Hz]"), or ""
    const unit_of = key => (/\[([^\]]+)\]/.exec(key?.title ?? "") ?? /\[([^\]]+)\]/.exec(key?.help ?? ""))?.[1] ?? "";
    // a number as words: a frequency scaled (782253.4 Hz is 782.25 kHz), a time in its own unit
    function with_unit(v, unit) {
        if (!UNITS.has(unit)) return String(v);
        return unit === "Hz" ? scaled(v, "Hz") : unit === "s" ? seconds(v) : `${Number(v.toPrecision(5))} ${unit}`;
    }
    // a setting's name without its unit
    const name_of = key => key.title.replace(BRACKETS, "");

    // ---- a setting's control, by what it takes: -> [element, the input, read() giving its value, undefined: left unset]
    const value = text => { try { return JSON.parse(text); } catch { return text; } };
    const shown = now => now === undefined ? "" : typeof now === "string" ? now : JSON.stringify(now);

    function typed(key, text, id) { // (many choices: typed, with the list to pick from)
        const input = el("input"), list = el("datalist");
        list.id = id;
        list.append(...key.choices.map(c => el("option", c)));
        input.setAttribute("list", id);
        input.placeholder = "type to find";
        input.value = text;
        const wrap = el("span", undefined, "control");
        wrap.append(input, list);
        return [wrap, input, () => input.value === "" ? undefined : input.value];
    }
    function chosen(key, text) { // (a few choices, or yes and no)
        const select = el("select"), options = key.choices.length ? key.choices.map(c => [c, c]) : [["true", "yes"], ["false", "no"]];
        if (text && !options.some(o => o[0] === text)) options.push([text, text]); // (a definition a search guessed)
        select.append(...[["", "default"], ...options].map(([v, said]) => Object.assign(el("option", said), {value: v})));
        select.value = text;
        return [select, select, () => select.value === "" ? undefined : key.choices.length ? select.value : select.value === "true"];
    }
    function plain(key, text) { // (a number, text, or JSON)
        const only = (...t) => key.types.every(x => t.includes(x)), input = el("input");
        if (only("integer", "number")) {
            input.type = "number";
            input.step = only("integer") ? "1" : "any";
        }
        const kind = key.types.includes("array") ? "a list, e.g. [1, 2]" : key.types.includes("object") ? "JSON" : only("integer") ? "a whole number" : only("integer", "number") ? "a number" : only("string") ? "text" : "";
        input.placeholder = [key.required ? "needed" : "optional", kind].filter(Boolean).join(": ");
        input.value = text;
        return [input, input, () => input.value === "" ? undefined : only("string") ? input.value : value(input.value)];
    }
    function control(key, now, id) {
        const text = shown(now);
        if (key.choices.length > LIST) return typed(key, text, id);
        if (key.choices.length || key.types.every(t => t === "boolean")) return chosen(key, text);
        return plain(key, text);
    }

    // ---- one setting: its name, unit and whether it is needed; the control; what it means; a way back to the default
    function setting(name, key, now, change) {
        const [control_, input, get] = control(key, now, `choices-${name}`);
        const row = el("div", undefined, `setting${now === undefined ? "" : " set"}`);
        const head = el("label", undefined, "name"), unit = unit_of(key);
        head.append(el("span", name_of(key)));
        if (unit) head.append(el("span", unit, "unit"));
        if (key.required) head.append(el("span", "required", "required"));
        head.title = `"${name}" in the profile`;
        input.id = `setting-${name}`;
        head.htmlFor = input.id;
        input.name = name;
        input.required = key.required;
        row.append(head, control_);
        if (key.help) row.append(el("small", key.help, "help"));
        const reset = button("default", () => { // (not for a setting that must be given)
            if (input.tagName === "SELECT") input.value = "";
            else input.value = "";
            row.classList.remove("set");
            reset.hidden = true;
            change();
        });
        reset.className = "reset";
        reset.title = "go back to the step's own default";
        reset.hidden = now === undefined || key.required;
        input.addEventListener("input", () => { row.classList.toggle("set", get() !== undefined); reset.hidden = get() === undefined || key.required; });
        head.append(reset);
        row.dataset.find = `${name} ${key.title} ${key.help}`.toLowerCase();
        return {row, get, input};
    }

    // ---- the form: what the step does; the settings it needs or has; the others behind "more"
    // `step` {category: kind, ...settings}, `shape` {category, kind, form} (what the server says it takes). `go` takes the
    // settings made into a step: with `label`, when its button is pressed (and `trying` from "Preview"); without, as each
    // is changed. `opened`: the kinds whose "more" is open (kept by the caller)
    function form(step, {category, kind, form: shape}, {go, label, trying, opened}) {
        const box = el("form", undefined, "fields"), read = new Map(), rest = el("details", undefined, "more");
        const tuning = el("details", undefined, "more");
        if (step.tune) { // (shown and given back beside the other settings, which builds the same)
            step = {...step.tune, ...step};
            delete step.tune;
        }
        const give = (to = go) => {
            $("note").textContent = "";
            const out = {...step};
            for (const [name, get] of read) {
                const v = get();
                if (v === undefined) delete out[name];
                else out[name] = v;
            }
            out[category] = kind;
            to(out);
        };
        const changed = () => { if (!label && box.reportValidity()) give(); };
        if (shape.about && !label) box.append(el("p", shape.about, "step-about"));
        const needed = ([name, key]) => key.required || name in step || name === "name" || name === shape.pick || name === "method";
        const keys = Object.entries(shape.keys);
        for (const entry of keys) {
            const {row, get, input} = setting(entry[0], entry[1], step[entry[0]], changed);
            read.set(entry[0], get);
            if (!label) input.addEventListener("change", changed);
            (entry[1].tune ? tuning : needed(entry) ? box : rest).append(row);
        }
        const more = rest.querySelectorAll(".setting");
        if (more.length) {
            const key = `${category} ${kind}`;
            rest.open = opened.has(key);
            rest.addEventListener("toggle", () => rest.open ? opened.add(key) : opened.delete(key));
            rest.append(el("summary", `More settings (${more.length})`));
            if (more.length > LIST) {
                const find = el("input", undefined, "find");
                find.type = "search";
                find.placeholder = "find a setting";
                find.addEventListener("input", () => { for (const row of more) row.hidden = !row.dataset.find.includes(find.value.toLowerCase()); });
                rest.querySelector("summary").after(find);
            }
            box.append(rest);
        }
        const tuned = tuning.querySelectorAll(".setting").length;
        if (tuned) {
            const key = `${category} ${kind} tuning`;
            tuning.open = opened.has(key) || keys.some(([name, k]) => k.tune && name in step);
            tuning.addEventListener("toggle", () => tuning.open ? opened.add(key) : opened.delete(key));
            tuning.prepend(el("summary", `Tuning (${tuned})`));
            box.append(tuning);
        }
        if (!keys.length) box.append(el("div", "this step has no settings", "muted"));
        if (label || trying) {
            const row = el("div", undefined, "actions");
            if (label) row.append(el("button", label));
            if (trying) row.append(button("Preview", () => { if (box.reportValidity()) give(trying); }));
            box.append(row);
        }
        box.addEventListener("submit", e => {
            e.preventDefault();
            if (label) give();
        });
        return box;
    }
    return {form, with_unit, unit_of, name_of};
})();
