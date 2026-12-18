"use strict";
// The generator view: a chain of steps (a profile's, changed or not, or one's own), a message made into a recording
// with it, and, where the server was started to transmit, that sent, or what comes in on a TAP interface. What the server says (profile and field names) goes in as text, never as HTML
{

const make = (tag, text, cls) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    if (cls) e.className = cls;
    return e;
};
let wanted = ""; // what was asked last, for an error said
let allowed = false, form = null, made = null, made_with = null, asked = null, tapping = false;
const unfolded = new Set(); // the steps whose settings are shown
let steps = [], edited = false, kinds = {}; // the chain as transmitted, whether it is no longer the profile's, step forms
const radio = shell.stream($("gen-radio"), {view: "generator"});
const profile = () => $("gen-profile").value.trim();
// (a profile as it is is sent by its name: only a chain changed, or one's own, as steps)
const chain = () => edited || !profile() ? {steps} : {};

const settled = () => {
    $("gen-send").disabled = !(allowed && made && $("gen-ok").checked);
    $("gen-tap").disabled = !(allowed && !tapping && $("gen-ok").checked);
    $("gen-tap").hidden = tapping;
    $("gen-untap").hidden = !tapping;
};

// ---- the chain

const shown = value => typeof value === "string" ? value : JSON.stringify(value);
function typed(text) {
    try { return JSON.parse(text); } catch { return text.trim(); }
}
const category = step => Object.keys(step).find(k => k in kinds) ?? (step.branch !== undefined ? "branch" : "?");

function changed() {
    edited = true;
    draw();
    ask_form();
}

function ask_form() {
    wanted = "";
    if (profile() || steps.length) shell.send({type: "gen_form", profile: profile(), ...chain()});
}

let making = false; // a Make is running
// Make waits for something to make it with
function ready() {
    const none = !profile() && !steps.length;
    $("gen-make").disabled = none || making;
    $("gen-make").title = none ? "choose a profile in Chain, or add steps to your own" : "";
    const hint = "Choose a profile in Chain (as zwave/r2), or add steps of your own.";
    if (none && !made) { $("gen-made").textContent = hint; $("gen-made").className = "muted"; }
    else if ($("gen-made").textContent === hint) $("gen-made").textContent = "";
}
$("gen-profile").addEventListener("input", ready);

function draw() {
    ready();
    $("gen-revert").hidden = !(edited && profile());
    $("gen-chain-said").textContent = !steps.length ? "data goes in at the first step, samples come out of the last"
        : edited ? "your own chain" : "the profile's, as transmitted: change what you like";
    $("gen-steps").replaceChildren(...steps.map((step, i) => {
        const item = make("li"), head = make("div", undefined, "head"), cat = category(step), of = kinds[cat]?.[step[cat]];
        item.dataset.cat = cat;
        // (one line a step: a click on it shows its settings)
        const name = make("button"), open = unfolded.has(i);
        name.type = "button";
        name.className = "name";
        name.setAttribute("aria-expanded", open);
        name.title = open ? "hide its settings" : "show its settings";
        const value = step.name ?? step.pulse ?? "";
        name.append(make("b", `${open ? "▾" : "▸"} ${i + 1}. ${cat}: ${step[cat] ?? ""}`), ...(typeof value === "string" && value ? [make("span", value, "muted")] : []));
        name.addEventListener("click", () => { unfolded[open ? "delete" : "add"](i); draw(); });
        head.append(name); // (as a definition writes it: the workbench's verbs say receiving)
        for (const [text, title, act, off] of [["↑", "earlier", () => steps.splice(i - 1, 0, ...steps.splice(i, 1)), !i],
                                               ["↓", "later", () => steps.splice(i + 1, 0, ...steps.splice(i, 1)), i === steps.length - 1],
                                               ["✕", "take it out", () => steps.splice(i, 1), false]]) {
            const b = make("button", text);
            b.type = "button";
            b.title = title;
            b.setAttribute("aria-label", title);
            if (text === "✕") b.className = "x";
            b.disabled = off;
            b.addEventListener("click", () => { act(); changed(); });
            head.append(b);
        }
        item.append(head);
        if (!open) return item;
        if (cat === "branch") {
            item.append(make("small", "frames of several kinds: as the profile has them", "muted"));
            return item;
        }
        for (const [key, value] of Object.entries(step)) {
            if (key === cat || key === "comment") continue;
            const label = make("label"), input = make("input");
            input.value = shown(value);
            input.title = of?.keys[key]?.help ?? "";
            input.addEventListener("change", () => {
                if (input.value.trim() === "") delete step[key];
                else step[key] = typed(input.value);
                changed();
            });
            label.append(make("span", key), input);
            item.append(label);
        }
        const more = Object.entries(of?.keys ?? {}).filter(([k]) => !(k in step));
        if (more.length) {
            const select = make("select");
            select.append(Object.assign(make("option", "+ setting…"), {value: ""}),
                          ...more.map(([k, v]) => Object.assign(make("option", k), {value: k, title: v.help})));
            select.addEventListener("change", () => {
                const key = select.value, f = of.keys[key];
                step[key] = f.choices[0] ?? "";
                changed();
            });
            item.append(select);
        }
        return item;
    }));
}

function offer_steps() {
    $("gen-add").replaceChildren(Object.assign(make("option", "+ add a step…"), {value: ""}), ...Object.entries(kinds).map(([cat, of]) => {
        const group = make("optgroup");
        group.label = {signal: "Signal", sync: "Synchronize", wave: "Modulate", symbol: "Symbols", code: "Code", link: "Frames and packets"}[cat] ?? cat;
        group.append(...Object.entries(of).map(([kind, f]) => Object.assign(make("option", f.verb ?? `${cat}: ${kind}`),
            {value: `${cat}/${kind}`, title: f.about ?? ""})));
        return group;
    }));
}

// the test data takes no text of its own
const chosen = () => { $("gen-data").disabled = $("gen-kind").value === "test"; };

function fields(msg) {
    form = msg;
    // (a profile of several kinds of frame takes no one message: its test data is what it can make)
    if (msg.branches) $("gen-kind").value = "test";
    else if ($("gen-kind").value === "test") $("gen-kind").value = "text";
    if (!edited && profile()) $("gen-kind").querySelector("[value=test]").disabled = false;
    chosen();
    $("gen-rate").placeholder = msg.rate ? `${msg.rate} (the profile's)` : "needed";
    $("gen-said").textContent = msg.fields.length ? `${msg.fields.length} the header takes: left empty, the profile's own` : "(this profile's frames have none to set)";
    $("gen-fields").replaceChildren(...msg.fields.map(f => {
        const label = make("label", f.name), input = make("input");
        input.name = f.name;
        input.placeholder = f.bits ? `${f.bits} bit${f.bits === 1 ? "" : "s"}` : "";
        input.autocomplete = "off";
        label.append(input);
        return label;
    }));
}

const HEARD = {
    state: msg => {
        allowed = msg.tx;
        $("gen-profiles").replaceChildren(...msg.profiles.map(p => Object.assign(make("option"), {value: p})));
        for (const id of ["gen-tx", "gen-tap-card"]) $(id).hidden = !allowed;
        $("gen-notx").hidden = allowed; // (Send stays, off, with the reason)
        settled();
    },
    form: msg => {
        if (msg.profile !== profile()) return;
        if (wanted === "" && $("gen-made").className === "warning") $("gen-made").textContent = ""; // (the chain is whole again)
        fields(msg);
    },
    steps: msg => {
        kinds = msg.forms;
        offer_steps();
        if (msg.profile !== profile()) return;
        if (msg.profile) { steps = msg.steps; edited = false; }
        $("gen-kind").querySelector("[value=test]").disabled = edited || !profile();
        draw();
    },
    tap: msg => {
        const t = msg.tap;
        tapping = !!t?.running;
        const said = !t ? "" : `${t.profile} → ${t.device} at ${(t.cf / 1e6).toFixed(3)} MHz · ` +
            (t.failed ? "failed" : !t.ready ? (t.running ? "starting…" : "stopped") :
             `${t.running ? "sending" : "stopped"}: ${t.packets} packets, ${t.bytes} bytes from ${t.interface}` +
             (t.left ? `, ${t.left} left out (${t.why})` : "") +
             (t.continuous ? `, idles between${t.latency_ms === null ? "" : `, last packet waited ${t.latency_ms} ms`}` +
              (t.dropped ? `, ${t.dropped} dropped` : "") + (t.underruns ? `, ${t.underruns} samples of underrun` : "") : ""));
        $("gen-tap-state").textContent = said;
        $("gen-tap-state").className = t?.failed ? "warning" : tapping ? "received" : "muted";
        $("gen-tap-log").hidden = !(t?.failed && t.log.length);
        $("gen-tap-log").textContent = t?.log.join("\n") ?? "";
        settled();
    },
    made: msg => {
        made = msg.name;
        $("gen-open-with").hidden = !made_with;
        $("gen-open-with").textContent = `Open with ${made_with}`;
        $("gen-made").textContent = `${msg.name}: ${msg.text}`;
        $("gen-made").className = "received";
        $("gen-after").hidden = false;
        making = false;
        $("gen-make").disabled = false;
        settled();
    },
    sent: msg => { $("gen-sent").textContent = msg.text; $("gen-sent").className = "received"; $("gen-send").disabled = false; settled(); },
    error: msg => {
        making = false;
        $("gen-make").disabled = false;
        $("gen-send").disabled = false;
        const at = wanted === "gen_tap" ? $("gen-tap-state") : wanted === "gen_send" ? $("gen-sent") : $("gen-made");
        at.className = "warning";
        at.textContent = msg.text;
        settled();
    },
};

$("gen-kind").addEventListener("change", chosen);
function load() {
    const name = profile();
    $("gen-about").hidden = !name;
    if (name === asked) return;
    asked = name;
    edited = false;
    if (!name) steps = [];
    shell.send({type: "gen_steps", profile: name});
    ask_form();
}
$("gen-profile").addEventListener("change", load);
$("gen-about").querySelector("button").addEventListener("click", () => shell.part("profiles").about(profile()));
$("gen-revert").addEventListener("click", () => { asked = null; load(); });
$("gen-add").addEventListener("change", () => {
    const [cat, kind] = $("gen-add").value.split("/");
    if (kind) steps.push({[cat]: kind});
    $("gen-add").value = "";
    changed();
});
$("gen").addEventListener("submit", e => {
    e.preventDefault();
    const sweeps = {};
    for (const part of $("gen-sweep").value.split(";").map(t => t.trim()).filter(Boolean)) {
        const [name, ...spec] = part.split("=");
        sweeps[name.trim()] = spec.join("=").trim();
    }
    making = true;
    $("gen-make").disabled = true;
    $("gen-made").textContent = "making…";
    $("gen-made").className = "muted";
    $("gen-after").hidden = true;
    made = null;
    made_with = profile() && !edited ? profile() : null; // (a chain of steps changed by hand is not the profile)
    wanted = "gen_make";
    shell.send({type: "gen_make", ...chain(), profile: profile(), rate: $("gen-rate").value.trim(), kind: $("gen-kind").value,
                data: $("gen-data").value, fields: set_fields(), repeat: $("gen-repeat").value, gap: $("gen-gap").value.trim(), sweeps,
                fuzz: $("gen-fuzz").value});
});
function set_fields() {
    const set = {};
    for (const input of $("gen-fields").querySelectorAll("input")) if (input.value.trim() !== "") set[input.name] = input.value.trim();
    return set;
}
$("gen-tap").addEventListener("click", () => {
    wanted = "gen_tap";
    $("gen-tap-state").textContent = "starting…";
    $("gen-tap-state").className = "muted";
    shell.send({type: "gen_tap", ...radio(), gain: $("gen-gain").value.trim(), interface: $("gen-interface").value.trim(),
                carry: $("gen-carry").value, profile: profile(), ...chain(), rate: $("gen-rate").value.trim(), fields: set_fields()});
});
$("gen-untap").addEventListener("click", () => shell.send({type: "gen_untap"}));
$("gen-open").addEventListener("click", () => {
    if (!made) return;
    shell.send({type: "open", name: made});
    document.querySelector('#tabs [data-tab="workbench"]').click();
});
$("gen-open-with").addEventListener("click", () => {
    if (!made || !made_with) return;
    shell.send({type: "open", name: made, profile: made_with});
    document.querySelector('#tabs [data-tab="workbench"]').click();
});
$("gen-ok").addEventListener("change", settled);
// the leave to transmit is for what was said when it was given: another radio, frequency or gain asks again
const regate = e => { if (e.target.id !== "gen-ok" && $("gen-ok").checked) { $("gen-ok").checked = false; $("gen-sent").textContent = "The radio or gain changed: tick the box again to transmit."; settled(); } };
for (const id of ["gen-radio", "gen-gain"]) $(id).addEventListener("change", regate);
$("gen-send").addEventListener("click", () => {
    if (!made || !$("gen-ok").checked) return;
    $("gen-send").disabled = true;
    $("gen-sent").textContent = "sending…";
    $("gen-sent").className = "muted";
    wanted = "gen_send";
    shell.send({type: "gen_send", name: made, ...radio(), gain: $("gen-gain").value.trim(), repeat: $("gen-times").value});
});

shell.view("generator", {
    handle: msg => HEARD[msg.type]?.(msg),
    link: () => ({query: {}, hash: {}}),
    reopen() { asked = null; load(); },
    shown() {
        if (asked === null) load();
        $("folder").textContent = "generator";
        for (const id of ["source", "clock", "counts", "note"]) $(id).textContent = "";
    },
});
}
