"use strict";
// Text as an editor shows it: `code.view` one text with line numbers and JSON's colors, `code.diff` two side by side with
// what differs marked. Everything goes in as text, never as HTML

const code = (() => {
    const AROUND = 3;          // unchanged lines kept either side of a change, before the rest fold
    const MOST = 4e6;          // cells of the line matching: past it, what is between the common ends is one change
    const TOKEN = /("(?:[^"\\]|\\.)*")(\s*:)?|(-?\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)|(\b(?:true|false|null)\b)/gi;

    // a line's characters [a, b) marked as changed, over its colors
    function line(text, a = 0, b = 0) {
        const out = el("code"), cuts = [];
        let at = 0;
        for (const m of text.matchAll(TOKEN)) {
            if (m.index > at) cuts.push([at, m.index, ""]);
            const end = m.index + (m[1] ?? m[3] ?? m[4]).length;
            cuts.push([m.index, end, m[1] ? (m[2] ? "tok-key" : "tok-string") : m[3] ? "tok-number" : "tok-word"]);
            at = end;
        }
        if (at < text.length) cuts.push([at, text.length, ""]);
        for (const [from, to, kind] of cuts) {
            const stops = [...new Set([from, to, a, b].filter(x => x >= from && x <= to))].sort((x, y) => x - y);
            for (let k = 0; k + 1 < stops.length; k++) {
                const marked = stops[k] >= a && stops[k] < b, classes = [kind, marked ? "mark" : ""].filter(Boolean).join(" ");
                const piece = text.slice(stops[k], stops[k + 1]);
                out.append(classes ? el("span", piece, classes) : piece);
            }
        }
        return out;
    }

    function view(text) {
        const box = el("div", undefined, "code"), bar = el("div", undefined, "code-bar"), body = el("div", undefined, "code-lines");
        const copy = button("Copy", async () => {
            try {
                await navigator.clipboard.writeText(text);
                copy.textContent = "Copied";
            } catch { copy.textContent = "Select it to copy"; }
            setTimeout(() => { copy.textContent = "Copy"; }, 1500);
        });
        bar.append(copy);
        text.replace(/\n$/, "").split("\n").forEach((t, i) => {
            const row = el("div", undefined, "code-row");
            row.append(el("i", String(i + 1)), line(t));
            body.append(row);
        });
        box.append(bar, body);
        return box;
    }

    // the lines of two texts in rows: {how: same | changed | removed | added, l: line number or null, r}
    function rows(a, b) {
        let head = 0, tail = 0;
        while (head < a.length && head < b.length && a[head] === b[head]) head++;
        while (tail < a.length - head && tail < b.length - head && a[a.length - 1 - tail] === b[b.length - 1 - tail]) tail++;
        const n = a.length - head - tail, m = b.length - head - tail, out = [], gone = [], come = [];
        const flush = () => {
            for (let k = 0; k < Math.max(gone.length, come.length); k++) {
                const l = gone[k] ?? null, r = come[k] ?? null;
                out.push({how: l === null ? "added" : r === null ? "removed" : "changed", l, r});
            }
            gone.length = come.length = 0;
        };
        const same = (i, j) => { flush(); out.push({how: "same", l: i, r: j}); };
        for (let k = 0; k < head; k++) same(k, k);
        if (n * m > MOST) {
            for (let i = 0; i < n; i++) gone.push(head + i);
            for (let j = 0; j < m; j++) come.push(head + j);
        } else {
            const best = Array.from({length: n + 1}, () => new Uint32Array(m + 1));
            for (let i = n - 1; i >= 0; i--)
                for (let j = m - 1; j >= 0; j--)
                    best[i][j] = a[head + i] === b[head + j] ? 1 + best[i + 1][j + 1] : Math.max(best[i + 1][j], best[i][j + 1]);
            for (let i = 0, j = 0; i < n || j < m;) {
                if (i < n && j < m && a[head + i] === b[head + j]) same(head + i++, head + j++);
                else if (j === m || (i < n && best[i + 1][j] >= best[i][j + 1])) gone.push(head + i++);
                else come.push(head + j++);
            }
        }
        for (let k = tail; k > 0; k--) same(a.length - k, b.length - k);
        flush();
        return out;
    }

    // where two lines differ: [from, to in the first, to in the second]
    function within(x, y) {
        let a = 0, t = 0;
        while (a < x.length && a < y.length && x[a] === y[a]) a++;
        while (t < x.length - a && t < y.length - a && x[x.length - 1 - t] === y[y.length - 1 - t]) t++;
        return [a, x.length - t, y.length - t];
    }

    const SIGNS = {same: ["", ""], changed: ["−", "+"], removed: ["−", ""], added: ["", "+"]};
    function diff(left, right) {
        const a = left.replace(/\n$/, "").split("\n"), b = right.replace(/\n$/, "").split("\n"), all = rows(a, b);
        const box = el("div", undefined, "code diff-view");
        const row = r => {
            const out = el("div", undefined, `diff-row ${r.how}`);
            const marks = r.how === "changed" ? within(a[r.l], b[r.r]) : null;
            const side = (at, lines, sign, to, name) => {
                const cell = el("div", undefined, `diff-side ${name}${at === null ? " none" : ""}`);
                if (at !== null) cell.append(el("i", String(at + 1)), el("b", sign), marks ? line(lines[at], marks[0], to) : line(lines[at]));
                return cell;
            };
            out.append(side(r.l, a, SIGNS[r.how][0], marks?.[1], "left"), side(r.r, b, SIGNS[r.how][1], marks?.[2], "right"));
            return out;
        };
        for (let k = 0; k < all.length;) {
            let end = k;
            while (end < all.length && all[end].how === "same") end++;
            const from = k + (k === 0 ? 0 : AROUND), to = end - (end === all.length ? 0 : AROUND);
            if (end > k && to - from > 1) {
                const hidden = all.slice(from, to), fold = button(`⋯ ${hidden.length} lines the same`, () => fold.replaceWith(...hidden.map(row)));
                fold.className = "diff-fold";
                box.append(...all.slice(k, from).map(row), fold, ...all.slice(to, end).map(row));
                k = end;
            } else if (end > k) {
                box.append(...all.slice(k, end).map(row));
                k = end;
            } else box.append(row(all[k++]));
        }
        const count = how => all.filter(r => how.includes(r.how)).length;
        return {node: box, added: count(["added", "changed"]), removed: count(["removed", "changed"])};
    }

    return {view, diff};
})();
