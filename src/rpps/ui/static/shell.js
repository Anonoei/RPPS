"use strict";
// The shell every view stands in: the socket, the tabs, and the file the user opens

const $ = id => document.getElementById(id);

const shell = (() => {
    const views = new Map(); // name -> {handle(msg), binary(buffer), reopen(), lost(), shown()}
    const here = new Set();  // the views the server has
    let ws = null, active = null;

    const online = () => !!ws && ws.readyState === WebSocket.OPEN;

    function send(msg) {
        if (online()) ws.send(JSON.stringify(msg));
    }

    function show(name) {
        active = name;
        for (const [n] of views) $(`view-${n}`).hidden = n !== name;
        $("tabs").hidden = here.size < 2;
        for (const tab of $("tabs").children) tab.classList.toggle("chosen", tab.dataset.tab === name);
        views.get(name).shown();
    }

    // whether the server is there: said in the footer, and across the top once it has not been. Without it what is on
    // the page can still be looked through (style.css says which controls need it)
    function linked(is) {
        if (!is && !document.body.classList.contains("offline"))
            for (const name of here) views.get(name).lost?.();
        document.body.classList.toggle("offline", !is);
        $("offline").hidden = is;
        $("dot").className = `status ${is ? "connected" : "disconnected"}`;
        $("link").textContent = is ? "connected" : "not connected";
    }

    let retry = null, wait = 0; // the next try, and the milliseconds before it: soon first, then less often

    function connect() {
        clearTimeout(retry);
        ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
        ws.binaryType = "arraybuffer";
        ws.onopen = () => {
            linked(true);
            wait = 0;
            $("note").textContent = "";
            for (const name of here) views.get(name).reopen();
        };
        ws.onmessage = e => {
            if (typeof e.data !== "string") {
                views.get("workbench").binary(e.data);
                return;
            }
            const msg = JSON.parse(e.data);
            if (msg.type === "show") { show(msg.view); return; }
            if (msg.type === "devices") { devices(msg); return; }
            if (msg.version) $("version").textContent = `RPPS ${msg.version}`;
            if (msg.type === "state") {
                here.add(msg.view);
                if (!active) show(msg.view); // (the first the server sends is the view of what it serves)
                else $("tabs").hidden = here.size < 2;
            }
            views.get(msg.view).handle(msg);
        };
        ws.onclose = () => {
            linked(false);
            wait = Math.min(wait * 2 || 250, 2000);
            retry = setTimeout(connect, wait);
        };
    }

    let limit = 1 << 25; // bytes the server takes of a file (it says)

    // a file, or a SigMF recording's two. Of a raw file too long to send, its start: only that is looked at anyway
    async function open(list) {
        const files = [...list];
        if (!files.length || !ws || ws.readyState !== WebSocket.OPEN) return;
        const meta = files.find(f => f.name.endsWith(".sigmf-meta"));
        const file = meta ? files.find(f => f.name.endsWith(".sigmf-data")) : files[0];
        if (!file || (!meta && file.name.endsWith(".sigmf-data"))) {
            $("note").textContent = "a SigMF recording is two files: choose its .sigmf-meta and .sigmf-data together";
            return;
        }
        if (file.size > limit && file.name.endsWith(".npy")) {
            $("note").textContent = `${file.name} is too large to send: give it to rpps serve instead`;
            return;
        }
        $("note").textContent = "";
        const data = await file.slice(0, limit).arrayBuffer();
        const [kind, format, fmt] = ($("format").value || "::").split(":");
        send({type: "upload", name: file.name, kind, format, fmt, meta: meta ? await meta.text() : null});
        ws.send(data);
        show("workbench");
    }

    $("open").addEventListener("click", () => $("file").click());
    $("file").addEventListener("change", e => { open(e.target.files); e.target.value = ""; });
    // a file dropped on the page (a layer being dragged carries no file)
    const files = e => [...e.dataTransfer.types].includes("Files");
    window.addEventListener("dragover", e => { if (files(e)) e.preventDefault(); });
    window.addEventListener("drop", e => { if (files(e)) { e.preventDefault(); open(e.dataTransfer.files); } });
    $("tabs").addEventListener("click", e => { if (e.target.dataset.tab) show(e.target.dataset.tab); });

    // a page come back to does not wait for the next try
    document.addEventListener("visibilitychange", () => {
        if (!document.hidden && ws && ws.readyState === WebSocket.CLOSED) connect();
    });
    window.addEventListener("DOMContentLoaded", connect); // (after the views' scripts)

    // ---- a stream's settings: a radio or published stream (found here and on servers), or raw I/Q from the network

    const LOOK = 10000; // ms between looks for radios while a list of them is shown
    const FORMATS = ["cf32", "ci16", "ci8", "cu8", "ci4", "cf16", "cf64", "ci32", "cu16", "cf32_be", "ci16_be",
                     "ci32_be", "cu16_be", "cf64_be", "cf16_be"];
    const VIAS = {radio: "Radio or server", tcp: "TCP I/Q", udp: "UDP I/Q"};
    // [name, label, the vias it is of (null: all), attributes]
    const FIELDS = [
        ["device", "Device", ["radio"], {list: "radios", placeholder: "pick one below", required: ""}],
        ["host", "Address", ["tcp", "udp"], {}],
        ["port", "Port", ["tcp", "udp"], {type: "number", min: 1, max: 65535, required: ""}],
        ["fmt", "Samples", ["tcp", "udp"], {options: Object.fromEntries(FORMATS.map(f => [f, f]))}],
        ["cf", "Frequency", null, {title: "the centre: 433.92M, 1.09G, 162.025 MHz", autocomplete: "off"}],
        ["rate", "Sample rate", null, {list: "rates", title: "2.4M, 250k, 20 MS/s", autocomplete: "off"}],
        ["gain", "Gain", ["radio"], {options: {"": "as the radio has it", auto: "automatic", set: "set it"}}],
        ["level", "Level", ["radio"], {type: "range", min: 0, max: 1, step: 0.01}],
        ["servers", "Also ask", ["radio"], {placeholder: "host or host:port",
            title: "a server that does not announce itself (those that do are found without being named)"}],
    ];
    const HOSTS = {tcp: "empty: listen", udp: "empty: all"};
    const RATES = {radio: "the radio's", tcp: "the sender's", udp: "the sender's"};
    const streams = [];
    let looked = 0, hold = () => false;

    const make = (tag, text, cls) => {
        const e = document.createElement(tag);
        if (text !== undefined) e.textContent = text;
        if (cls) e.className = cls;
        return e;
    };

    // the settings in `box`, kept for next time -> () => them, as the server takes a stream
    function stream(box, {rate = false} = {}) { // rate: the sample rate must be said
        let was = {};
        try { was = JSON.parse(localStorage.getItem(`stream-${box.id}`)) ?? {}; } catch { /* nothing kept */ }
        const inputs = {}, rows = [];
        const field = (name, label, vias, {options, ...attributes}) => {
            const row = make("label"), input = make(options ? "select" : "input");
            for (const [value, text] of Object.entries(options ?? {})) input.append(Object.assign(make("option", text), {value}));
            for (const [k, v] of Object.entries(attributes)) input.setAttribute(k, v);
            input.name = name;
            if (was[name] !== undefined) input.value = was[name];
            else if (name === "level") input.value = 0.5;
            row.append(make("span", label), input);
            box.append(row);
            inputs[name] = input;
            rows.push([row, vias]);
        };
        field("via", "Type", null, {options: VIAS});
        for (const f of FIELDS) field(...f);
        const list = make("div", undefined, "found"), problems = make("small", undefined, "warning");
        box.append(list, problems);
        rows.push([list, ["radio"]], [problems, ["radio"]]);

        const via = () => inputs.via.value;
        const shape = () => {
            for (const [row, vias] of rows) {
                row.hidden = vias !== null && !vias.includes(via());
                if (row.contains(inputs.level)) row.hidden ||= inputs.gain.value !== "set";
                const input = row.querySelector("input, select");
                if (input && row.tagName === "LABEL") input.disabled = row.hidden; // (not checked, not sent)
            }
            inputs.host.placeholder = HOSTS[via()] ?? "";
            inputs.cf.placeholder = via() === "radio" ? "433.92M" : "if known";
            inputs.rate.placeholder = rate ? "2.4M (needed)" : RATES[via()];
            inputs.rate.required = rate || via() !== "radio";
            said();
        };
        const said = () => { inputs.level.previousSibling.textContent = `Level ${Math.round(100 * inputs.level.value)}%`; };
        box.addEventListener("input", e => { if (e.target === inputs.level) said(); });
        const kept = () => localStorage.setItem(`stream-${box.id}`,
            JSON.stringify(Object.fromEntries(Object.entries(inputs).map(([name, input]) => [name, input.value]))));
        box.addEventListener("change", e => {
            kept();
            if (e.target === inputs.gain) shape();
            if (e.target === inputs.via) { shape(); look(true); }
            if (e.target === inputs.servers) { e.stopPropagation(); look(true); } // (not a setting of the stream)
        });
        inputs.device.addEventListener("input", mark);
        function mark() {
            for (const b of list.children) b.classList.toggle("chosen", b.dataset.target === inputs.device.value);
        }
        shape();
        streams.push({box, via, servers: () => inputs.servers.value.trim(), show(radios, said) {
            list.replaceChildren(...radios.map(r => {
                const b = make("button");
                b.type = "button";
                b.dataset.target = r.target;
                b.title = r.target;
                b.append(make("span", r.label), make("small", r.state, "muted"));
                b.addEventListener("click", () => {
                    inputs.device.value = r.target;
                    if (r.fixed) { inputs.cf.value = inputs.rate.value = inputs.gain.value = ""; shape(); }
                    mark();
                    inputs.device.dispatchEvent(new Event("change", {bubbles: true}));
                });
                return b;
            }));
            problems.textContent = said.join("; ");
            mark();
        }});
        const settings = () => {
            const v = name => inputs[name].disabled ? "" : inputs[name].value.trim();
            return {via: via(), device: v("device"), host: v("host"), port: v("port"), fmt: v("fmt"), cf: v("cf"),
                    fs: v("rate"), gain: v("gain") === "set" ? v("level") : v("gain")};
        };
        // another centre frequency [Hz], as if typed
        settings.tune = hz => { inputs.cf.value = `${Number((hz / 1e6).toFixed(6))}M`; kept(); };
        return settings;
    }

    // a waterfall's colours, weakest (0) to strongest (255)
    const SCALE = [[8, 8, 20], [38, 50, 110], [40, 120, 140], [140, 180, 90], [250, 230, 120]];
    const shade = v => {
        const at = v / 255 * (SCALE.length - 1), i = Math.min(SCALE.length - 2, Math.floor(at)), f = at - i;
        return SCALE[i].map((c, k) => c + (SCALE[i + 1][k] - c) * f);
    };

    // radios are looked for while a list of them can be seen: at once when one first is, then every LOOK
    function look(now = false) {
        const seen = streams.filter(s => s.box.offsetParent !== null && s.via() === "radio");
        if (!seen.length) { looked = 0; return; }
        if (!now && looked && (performance.now() - looked < LOOK || hold())) return;
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        looked = performance.now();
        send({type: "devices", servers: seen[0].servers()});
    }
    setInterval(look, 500);

    function devices(msg) {
        $("radios").replaceChildren(...msg.radios.map(r => Object.assign(make("option", r.label), {value: r.target})));
        for (const s of streams) s.show(msg.radios, msg.problems);
    }

    return {send, stream, shade, online, hold: fn => { hold = fn; }, view: (name, view) => views.set(name, view), is: name => active === name,
        limit: bytes => { limit = bytes; }};
})();
