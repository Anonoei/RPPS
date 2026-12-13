"use strict";
// The shell every view stands in: the socket, the tabs, and the file the user opens

const $ = id => document.getElementById(id);

const shell = (() => {
    const views = new Map(); // name -> {handle(msg), binary(buffer), reopen(), lost(), shown(), link()}
    const here = new Set();  // the views the server has
    let ws = null, active = null;

    const online = () => !!ws && ws.readyState === WebSocket.OPEN;

    function send(msg) {
        if (online()) ws.send(JSON.stringify(msg));
    }

    // ---- the address: the view and its settings, so that a reload or a bookmark comes back to them. A view's link() is
    // {query, hash}; what the page was opened with is `opened`. Opening a link starts nothing: no radio, no run

    const params = text => Object.fromEntries(new URLSearchParams(text));
    const opened = {query: params(location.search), hash: params(location.hash.slice(1))};
    let wanted = ["monitor", "workbench", "generator"].includes(opened.query.view) ? opened.query.view : null;

    function save(push = false) {
        if (!active || wanted) return; // (the view asked for has not come yet)
        const {query = {}, hash = {}} = views.get(active).link();
        const text = o => new URLSearchParams(Object.entries(o).filter(([, v]) => v !== "" && v != null)).toString();
        const tail = text(hash);
        const url = `${location.pathname}?${text({view: active, ...query})}${tail ? `#${tail}` : ""}`;
        if (url !== location.pathname + location.search + location.hash) history[push ? "pushState" : "replaceState"](null, "", url);
    }
    // (after what the change or click itself does)
    for (const kind of ["change", "click"]) document.addEventListener(kind, () => setTimeout(save), true);
    window.addEventListener("popstate", () => {
        const view = params(location.search).view;
        if (here.has(view) && view !== active) show(view);
    });

    // the element each view is; a part (the bursts of the workbench's file) has no page of its own
    const BODIES = {monitor: "view-monitor", workbench: "view-workbench", generator: "view-generator"};
    const PARTS = {bursts: "workbench"}; // a part -> the view it is in

    function show(name) {
        active = name;
        document.title = `rpps · ${name}`;
        for (const id of new Set(Object.values(BODIES))) $(id).hidden = id !== BODIES[name];
        $("tabs").hidden = here.size < 2;
        for (const tab of $("tabs").children) tab.classList.toggle("chosen", tab.dataset.tab === name);
        mount(name);
        views.get(name).shown();
        for (const [part, of] of Object.entries(PARTS)) if (of === name) views.get(part)?.shown();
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
            if (msg.type === "show") { show(msg.view); save(true); return; }
            if (msg.type === "devices") { devices(msg); return; }
            if (msg.version) $("version").textContent = `RPPS ${msg.version}`;
            if (msg.type === "state" && !PARTS[msg.view]) {
                here.add(msg.view);
                if (msg.view === wanted) { wanted = null; show(msg.view); }
                else if (!active) show(msg.view); // (the first the server sends is the view of what it serves)
                else $("tabs").hidden = here.size < 2;
            }
            views.get(msg.view).handle(msg);
            save();
        };
        ws.onclose = () => {
            linked(false);
            wait = Math.min(wait * 2 || 250, 2000);
            retry = setTimeout(connect, wait);
        };
    }

    // a file the server makes (rpps.ui.download), kept by the browser; why there is none is said at the top
    async function download(kind, params = {}) {
        $("note").textContent = "";
        try {
            const r = await fetch(`download/${kind}?${new URLSearchParams(params)}`);
            if (!r.ok) throw new Error((await r.text()).trim());
            const a = document.createElement("a");
            a.href = URL.createObjectURL(await r.blob());
            a.download = /filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") ?? "")?.[1] ?? kind;
            document.body.append(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(a.href), 10000);
        } catch (e) {
            $("note").textContent = `no download: ${e.message}`;
        }
    }
    const downloader = (text, title, kind, params = () => ({})) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "download";
        b.textContent = `⤓ ${text}`;
        b.title = title;
        b.addEventListener("click", e => { e.stopPropagation(); download(kind, params()); });
        return b;
    };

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
        if (active !== "workbench") show("workbench");
    }

    $("open").addEventListener("click", () => $("file").click());
    $("file").addEventListener("change", e => { open(e.target.files); e.target.value = ""; });
    // a file dropped on the page (a layer being dragged carries no file)
    const files = e => [...e.dataTransfer.types].includes("Files");
    window.addEventListener("dragover", e => { if (files(e)) e.preventDefault(); });
    window.addEventListener("drop", e => { if (files(e)) { e.preventDefault(); open(e.dataTransfer.files); } });
    $("tabs").addEventListener("click", e => {
        if (!e.target.dataset.tab) return;
        show(e.target.dataset.tab);
        save(true);
    });

    // a page come back to does not wait for the next try
    document.addEventListener("visibilitychange", () => {
        if (!document.hidden && ws && ws.readyState === WebSocket.CLOSED) connect();
    });
    window.addEventListener("DOMContentLoaded", connect); // (after the views' scripts)

    // ---- a stream's settings: a radio or published stream (found here and on servers), or raw I/Q from the network

    const FORMATS = ["cf32", "ci16", "ci8", "cu8", "ci4", "cf16", "cf64", "ci32", "cu16", "cf32_be", "ci16_be",
                     "ci32_be", "cu16_be", "cf64_be", "cf16_be"];
    const VIAS = {radio: "Radio or server", tcp: "TCP I/Q", udp: "UDP I/Q"};
    // [name, label, the vias it is of (null: all), attributes]
    const FIELDS = [
        ["servers", "Server", ["radio"], {placeholder: "empty: this machine's radios",
            title: "a pysdrlib server to use the radios of, as 10.0.0.5 or 10.0.0.5:5556. Servers that announce themselves are listed " +
            "without being named"}],
        ["device", "Device", ["radio"], {list: "radios", placeholder: "pick one below", required: "",
            title: "a radio below, or typed: a driver (hackrf), one unit (hackrf@SERIAL), a published stream (shm@NAME). " +
            "With a Server, leave it empty and the server chooses the radio nearest the frequency and sample rate"}],
        ["host", "Address", ["tcp", "udp"], {}],
        ["port", "Port", ["tcp", "udp"], {type: "number", min: 1, max: 65535, required: ""}],
        ["fmt", "Samples", ["tcp", "udp"], {options: Object.fromEntries(FORMATS.map(f => [f, f]))}],
        ["cf", "Frequency", null, {title: "the centre: 433.92M, 1.09G, 162.025 MHz", autocomplete: "off"}],
        ["rate", "Sample rate", null, {title: "any rate: 2.4M, 192k, 1.234567 MS/s (pysdrlib's DDC makes those the radio has not)",
            autocomplete: "off"}],
        ["gain", "Gain", ["radio"], {title: "auto suits most bands; the track ones follow a band that changes",
            options: {auto: "auto: best SNR, set once", "auto-clip": "auto-clip: most gain, set once",
            track: "track: kept at best SNR", "track-clip": "track-clip: kept at most gain",
            agc: "agc: the radio's own (some radios)", set: "a level", db: "decibels", "": "as the radio has it"}}],
        ["level", "Level", ["radio"], {type: "range", min: 0, max: 1, step: 0.01}],
        ["db", "Decibels", ["radio"], {type: "number", step: "any", required: ""}],
        ["lo", "DC leakage", ["radio"], {title: "tune the radio off and shift back, so its own spike is outside what you see; " +
            "it must have room to run faster", options: {"": "at the centre", auto: "moved out (LO offset)"}}],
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

    const STREAM = ["via", "device", "host", "port", "fmt", "cf", "rate", "lo"]; // what a link says of a stream, and its gain

    // the settings in `box`, kept for next time -> () => them, as the server takes a stream
    function stream(box, {rate = false, view} = {}) { // rate: the sample rate must be said; view: whose link is of it (or a list)
        let was = {};
        try { was = JSON.parse(localStorage.getItem(`stream-${box.id}`)) ?? {}; } catch { /* nothing kept */ }
        const q = opened.query;
        if ([view].flat().includes(q.view) && (q.device || q.port)) { // (a link's settings, whole, in place of those kept)
            was = {via: "radio", servers: was.servers, level: was.level, ...Object.fromEntries(STREAM.map(k => [k, q[k] ?? ""]))};
            if (!was.via) was.via = "radio";
            const db = /^(.*)db$/i.exec(q.gain ?? "");
            was.gain = db ? "db" : !q.gain ? "" : Number.isNaN(Number(q.gain)) ? q.gain : "set";
            if (db) was.db = db[1];
            if (was.gain === "set") was.level = q.gain;
        }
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
        // what is picked (a server, a radio of it), then how it is tuned, then the receiver's settings
        const part = (text, vias) => { const h = make("div", text, "part muted"); box.append(h); rows.push([h, vias]); };
        const hint = make("small", undefined, "muted");
        const list = make("div", undefined, "found"), problems = make("small", undefined, "warning");
        const again = make("button", "Look again");
        again.type = "button";
        again.title = "look for radios here and on the servers again (a radio plugged in since)";
        again.addEventListener("click", () => look(true));
        const radios = make("div", undefined, "radios");
        radios.append(make("span", "Radios found", "muted"), again);
        for (const f of FIELDS) {
            if (f[0] === "cf") part("Tuning", null);
            if (f[0] === "gain") part("Receiver", ["radio"]);
            field(...f);
            if (f[0] === "device") {
                box.append(hint, radios, list, problems);
                rows.push([hint, ["radio"]], [radios, ["radio"]], [list, ["radio"]], [problems, ["radio"]]);
            }
        }

        const via = () => inputs.via.value;
        const shape = () => {
            for (const [row, vias] of rows) {
                row.hidden = vias !== null && !vias.includes(via());
                if (row.contains(inputs.level)) row.hidden ||= inputs.gain.value !== "set";
                if (row.contains(inputs.db)) row.hidden ||= inputs.gain.value !== "db";
                const input = row.querySelector("input, select");
                if (input && row.tagName === "LABEL") input.disabled = row.hidden; // (not checked, not sent)
            }
            inputs.host.placeholder = HOSTS[via()] ?? "";
            inputs.cf.placeholder = via() === "radio" ? "433.92M" : "if known";
            inputs.rate.placeholder = rate ? "2.4M (needed)" : RATES[via()];
            inputs.rate.required = rate || via() !== "radio";
            inputs.device.required = !inputs.servers.value.trim(); // (a server chooses where none is picked)
            inputs.device.placeholder = inputs.servers.value.trim() ? "empty: the server chooses the radio that fits" : "pick one below";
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
            if (e.target === inputs.servers) { shape(); e.stopPropagation(); look(true); } // (not a setting of the stream)
        });
        // an address typed where a radio goes is a server: say how it is written (a server alone is HOST/)
        const ADDRESS = /^[\w.-]+(:\d+)?$/;
        const advise = () => {
            const v = inputs.device.value.trim();
            const known = [...$("radios").options].some(o => o.value === v);
            hint.textContent = !known && ADDRESS.test(v) && /[.:]/.test(v) ? "That looks like a server: enter it under Server, and leave Device empty to let it choose" : "";
        };
        inputs.device.addEventListener("input", () => { mark(); advise(); });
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
                    if (r.fixed) { inputs.cf.value = inputs.rate.value = inputs.gain.value = inputs.lo.value = ""; shape(); }
                    mark();
                    inputs.device.dispatchEvent(new Event("change", {bubbles: true}));
                });
                return b;
            }));
            problems.textContent = said.join("; ") || (radios.length ? "" : "No radios found: plug one in, or enter a server above");
            mark();
            advise();
        }});
        const settings = () => {
            const v = name => inputs[name].disabled ? "" : inputs[name].value.trim();
            return {via: via(), device: v("device"), servers: v("servers"), host: v("host"), port: v("port"), fmt: v("fmt"), cf: v("cf"),
                    fs: v("rate"), lo: v("lo"),
                    gain: {set: () => v("level"), db: () => v("db") && `${v("db")}dB`}[v("gain")]?.() ?? v("gain")};
        };
        // what a link says of them: nothing where no stream is named
        settings.link = () => {
            const {via, device, host, port, fmt, cf, fs, gain, lo} = settings();
            if (!(via === "radio" ? device : port)) return {};
            return {via: via === "radio" ? "" : via, device, host, port, fmt, cf, rate: fs, gain, lo};
        };
        // whether the sample rate must be said (a monitor run needs it; a workbench stream has the radio's)
        settings.needRate = need => { rate = need; shape(); };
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

    // radios are looked for when a list of them first can be seen, when the server changes and when asked (a look scans
    // the USB bus and asks the servers: not something to repeat while a radio is streaming)
    function look(now = false) {
        const seen = streams.filter(s => s.box.offsetParent !== null && s.via() === "radio");
        if (!seen.length) { looked = 0; return; }
        if (!now && looked) return;
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        looked = performance.now();
        send({type: "devices", servers: seen[0].servers()});
    }
    setInterval(look, 500);

    function devices(msg) {
        $("radios").replaceChildren(...msg.radios.map(r => Object.assign(make("option", r.label), {value: r.target})));
        for (const s of streams) s.show(msg.radios, msg.problems);
    }

    // ---- the source: one element for the Monitor and the Workbench, a File, a Stream or a Recording, shown in the view that
    // is, with what is of that view alone (data-for) shown; its settings are the same in both

    const sourcebox = $("sourcebox"), KINDS = ["file", "stream", "capture"];
    let kind = (() => {
        let kept = "file";
        try { kept = JSON.parse(localStorage.getItem("source_kind")) ?? "file"; } catch { /* nothing kept */ }
        const asked = opened.query.source;
        return [asked, kept].find(k => KINDS.includes(k)) ?? "file";
    })();
    function paint() {
        for (const b of $("kinds").children) b.classList.toggle("chosen", b.dataset.kind === kind);
        for (const part of sourcebox.querySelectorAll("[data-source]")) part.hidden = part.dataset.source !== kind;
    }
    function choose(k) {
        if (!KINDS.includes(k)) return;
        kind = k;
        localStorage.setItem("source_kind", JSON.stringify(kind));
        paint();
        document.dispatchEvent(new Event("source-kind"));
    }
    $("kinds").addEventListener("click", e => { if (e.target.dataset.kind) choose(e.target.dataset.kind); });
    sourcebox.addEventListener("click", e => e.stopPropagation()); // (not a click on the card the workbench keeps it in)
    const tuned = stream($("tune-stream"), {view: ["monitor", "workbench"]});
    function mount(view) {
        for (const part of sourcebox.querySelectorAll("[data-for]")) part.hidden = part.dataset.for !== view;
        if (view === "monitor") { $("run-source").append(sourcebox); sourcebox.hidden = false; } // (the workbench puts it in its own card)
        tuned.needRate(view === "monitor");
        paint();
    }

    return {download, downloader, send, stream, tuned, kind: () => kind, choose, paint, shade, online, opened, save, hold: fn => { hold = fn; }, view: (name, view) => views.set(name, view), part: name => views.get(name), is: name => active === name,
        limit: bytes => { limit = bytes; }};
})();
