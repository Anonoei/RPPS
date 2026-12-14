"use strict";
// The generator view: a message composed for a profile's transmitter, made into a recording, and, where the server
// was started to transmit, sent. What the server says (profile and field names) goes in as text, never as HTML
{

const make = (tag, text, cls) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    if (cls) e.className = cls;
    return e;
};
let allowed = false, form = null, made = null, asked = "";
const radio = shell.stream($("gen-radio"), {view: "generator"});

const settled = () => { $("gen-send").disabled = !(allowed && made && $("gen-ok").checked); };

function fields(msg) {
    form = msg;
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
        $("gen-tx").hidden = !allowed;
        $("gen-notx").hidden = allowed;
        settled();
    },
    form: msg => { if (msg.profile === $("gen-profile").value.trim()) fields(msg); },
    made: msg => {
        made = msg.name;
        $("gen-made").textContent = `${msg.name}: ${msg.text}`;
        $("gen-made").className = "received";
        $("gen-after").hidden = false;
        $("gen-make").disabled = false;
        settled();
    },
    sent: msg => { $("gen-sent").textContent = msg.text; $("gen-sent").className = "received"; $("gen-send").disabled = false; settled(); },
    error: msg => {
        $("gen-make").disabled = false;
        $("gen-send").disabled = false;
        $("gen-made").className = $("gen-sent").className = "warning";
        (made && msg.text.includes("send") ? $("gen-sent") : $("gen-made")).textContent = msg.text;
        settled();
    },
};

$("gen-profile").addEventListener("change", () => {
    const name = $("gen-profile").value.trim();
    if (name && name !== asked) { asked = name; shell.send({type: "gen_form", profile: name}); }
});
$("gen").addEventListener("submit", e => {
    e.preventDefault();
    const sweeps = {};
    for (const part of $("gen-sweep").value.split(";").map(t => t.trim()).filter(Boolean)) {
        const [name, ...spec] = part.split("=");
        sweeps[name.trim()] = spec.join("=").trim();
    }
    const set = {};
    for (const input of $("gen-fields").querySelectorAll("input")) if (input.value.trim() !== "") set[input.name] = input.value.trim();
    $("gen-make").disabled = true;
    $("gen-made").textContent = "making…";
    $("gen-made").className = "muted";
    $("gen-after").hidden = true;
    made = null;
    shell.send({type: "gen_make", profile: $("gen-profile").value.trim(), rate: $("gen-rate").value.trim(), kind: $("gen-kind").value,
                data: $("gen-data").value, fields: set, repeat: $("gen-repeat").value, gap: $("gen-gap").value.trim(), sweeps,
                fuzz: $("gen-fuzz").value});
});
$("gen-open").addEventListener("click", () => {
    if (!made) return;
    shell.send({type: "open", name: made});
    document.querySelector('#tabs [data-tab="workbench"]').click();
});
$("gen-ok").addEventListener("change", settled);
$("gen-send").addEventListener("click", () => {
    if (!made || !$("gen-ok").checked) return;
    $("gen-send").disabled = true;
    $("gen-sent").textContent = "sending…";
    $("gen-sent").className = "muted";
    shell.send({type: "gen_send", name: made, ...radio(), gain: $("gen-gain").value.trim(), repeat: $("gen-times").value});
});

shell.view("generator", {
    handle: msg => HEARD[msg.type]?.(msg),
    link: () => ({query: {}, hash: {}}),
    reopen() { asked = ""; },
    shown() {
        $("folder").textContent = "generator";
        for (const id of ["source", "clock", "counts", "note"]) $(id).textContent = "";
    },
});
}
