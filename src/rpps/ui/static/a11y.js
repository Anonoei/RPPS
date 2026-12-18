"use strict";
// What assistive technology is told of the page's buttons: the tabs (arrows move between them), and the segments that
// choose one of a few (pressed or not). The views mark the choice with the class `chosen`; this says it in words.
{
const TABS = "#tabs > button", SEGMENTS = ".segments > button";

function mark(root = document) {
    for (const tab of root.querySelectorAll(TABS)) {
        const on = tab.classList.contains("chosen");
        tab.setAttribute("aria-selected", on);
        tab.tabIndex = on ? 0 : -1;
        if (on) tab.setAttribute("aria-current", "page"); else tab.removeAttribute("aria-current");
    }
    for (const b of root.querySelectorAll(SEGMENTS)) b.setAttribute("aria-pressed", b.classList.contains("chosen"));
}

new MutationObserver(() => mark()).observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ["class"]});
mark();

document.getElementById("tabs").addEventListener("keydown", e => {
    const tabs = [...document.querySelectorAll(TABS)].filter(t => !t.hidden), at = tabs.indexOf(document.activeElement);
    const to = {ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: tabs.length - 1}[e.key];
    if (at < 0 || to === undefined) return;
    e.preventDefault();
    const next = tabs[(to + tabs.length) % tabs.length];
    next.focus();
    next.click();
});
}
