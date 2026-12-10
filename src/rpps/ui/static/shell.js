"use strict";
// The shell every view stands in: the socket, the tabs, and the file the user opens

const $ = id => document.getElementById(id);

const shell = (() => {
    const views = new Map(); // name -> {handle(msg), binary(buffer), reopen(), shown()}
    const here = new Set();  // the views the server has
    let ws = null, active = null;

    function send(msg) {
        if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
    }

    function show(name) {
        active = name;
        for (const [n] of views) $(`view-${n}`).hidden = n !== name;
        $("tabs").hidden = here.size < 2;
        for (const tab of $("tabs").children) tab.classList.toggle("chosen", tab.dataset.tab === name);
        views.get(name).shown();
    }

    // whether the server is there: said in the footer, and across the top once it has not been
    function linked(is) {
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
    return {send, view: (name, view) => views.set(name, view), is: name => active === name, limit: bytes => { limit = bytes; }};
})();
