// Where a convolutional code's stream starts, over rows of soft values, as rpps.sync.Puncture: each window of n values
// at fixed places is tried at every offset into the puncture period and every turn of the symbols: decoded
// (viterbi.wgsl), coded again and compared. A row holds its values until it decides; after that they pass, turned, the
// offset taken off once. The last window of every `check` (and the one after a bad one) is tried again, kept in the fifo
// until then, and two bad ones start the search anew. H = P offsets x R turns, hypothesis h = turn P + offset.
struct Params { rows: u32, incap: u32, F: u32, n: u32, period: u32, k: u32, R: u32, H: u32,
                Wn: u32, T: u32, outs: u32, steps_P: u32, flush: u32, max_windows: u32, decisive: f32, equivalent: f32,
                cap: u32, check: u32, lost: f32, warm: u32 };
// flags: 1 decided, 2 the offset taken off, 4 at a flush, more to search. pos: the values before the fifo's first, from the
// search's start; kept: given already, at the fifo's start; watch: the window to check; noise: what a hypothesis of nothing
// scores (0: not checked); sent: values given since the decoder's puncture period began; pad: erasures after `out`
struct State { held: u32, windows: u32, hyp: u32, flags: u32, drop: u32, out: u32, first: u32, pad: u32,
               pos: u32, kept: u32, watch: u32, fails: u32, sent: u32, noise: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<State>;
@group(0) @binding(4) var<storage, read> arrived: array<u32>;
@group(0) @binding(5) var<storage, read_write> slot: array<u32>;
@group(0) @binding(6) var<storage, read_write> sizes: array<u32>;
@group(0) @binding(7) var<storage, read> slot_of: array<u32>;
@group(0) @binding(8) var<storage, read_write> list_: array<u32>;
@group(0) @binding(9) var<storage, read> listed: array<u32>;
@group(0) @binding(10) var<storage, read> turns: array<vec2<u32>>;    // [R, k]: (bit taken, inverted)
@group(0) @binding(11) var<storage, read> rank: array<i32>;           // [steps_P, outs]: a value's place in a period
@group(0) @binding(12) var<storage, read> sign_: array<f32>;
@group(0) @binding(13) var<storage, read> decided: array<u32>;        // [words, tw]
@group(0) @binding(14) var<storage, read> next_: array<vec2<u32>>;    // [S, 2 inputs]: (state after, code bits sent)
@group(0) @binding(15) var<storage, read_write> wrong: array<u32>;    // [words]
@group(0) @binding(16) var<storage, read_write> count: array<u32>;
@group(0) @binding(17) var<storage, read_write> totals: array<f32>;   // [rows, H]

fn grid(g: vec3<u32>, wg: vec3<u32>) -> u32 { return g.y*wg.x*256u + g.x; }
fn per_period() -> u32 { var p = 0u; for (var i = 0u; i < u.steps_P*u.outs; i++) { p += u32(rank[i] >= 0); } return p; }

@compute @workgroup_size(256)
fn append(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.incap) { return; }
    let c = t/u.incap; let j = t % u.incap;
    if (j < arrived[c] && state[c].held + j < u.F) { dst[c*u.F + state[c].held + j] = src[t]; }
}

// windows a row has whole from its next one
fn ready(c: u32) -> u32 {
    let held = min(state[c].held + arrived[c], u.F);
    if ((state[c].flags & 1u) != 0u) { // the window to check, once it and a period after it are held; and the one
        // after it too, tried if the first is bad
        let end = state[c].pos + held;
        let first = (state[c].watch + 1u)*u.n + u.period;
        if (state[c].noise <= 0.0 || end < first) { return 0u; }
        return 1u + u32(end >= first + u.n);
    }
    if (held < u.period) { return 0u; }
    let whole = (held - u.period)/u.n;
    if (whole <= state[c].windows) { return 0u; }
    return min(min(whole, u.max_windows) - min(state[c].windows, u.max_windows), u.Wn);
}

// a row's trials in this call: every hypothesis (Wn windows apart) while it searches, its own alone to check it
fn trials(c: u32) -> u32 {
    let w = ready(c);
    if (w == 0u || (state[c].flags & 1u) != 0u) { return w; }
    return u.H*u.Wn;
}

// each trial's row, a row's together from slot[c] on; and the dispatch sizes: cut, Viterbi, compare
@compute @workgroup_size(1)
fn plan() {
    var words = 0u;
    for (var c = 0u; c < u.rows; c++) {
        let m = trials(c);
        slot[c] = words;
        for (var i = 0u; i < m; i++) { list_[words + i] = c; }
        words += m;
    }
    let items = array<u32, 3>((words*u.T*u.outs + 255u)/256u, words, words);
    for (var i = 0u; i < 3u; i++) {
        let x = min(items[i], 65535u);
        sizes[3u*i] = x;
        sizes[3u*i + 1u] = select(0u, (items[i] + x - 1u)/x, x > 0u);
        sizes[3u*i + 2u] = 1u;
    }
}

// whether trial w is row c's (list_ past this call's trials is left from before)
fn has(c: u32, w: u32) -> bool { return c < u.rows && w >= slot_of[c] && w - slot_of[c] < trials(c); }

// trial w of row c: (hypothesis, window)
fn which(c: u32, w: u32) -> vec2<u32> {
    let at = w - slot_of[c];
    if ((state[c].flags & 1u) != 0u) { return vec2<u32>(state[c].hyp, at); }
    return vec2<u32>(at/u.Wn, at % u.Wn);
}

// value i of a trial's n: the window turned, then (past its end) the period after it as it came, from `offset` on
fn trial(c: u32, at: u32, h: u32, i: u32) -> f32 {
    let offset = h % u.period;
    let turn = h/u.period;
    let j = offset + i;
    if (j >= u.n) { return src[c*u.F + at + j]; }
    let b = turns[turn*u.k + j % u.k];
    let v = src[c*u.F + at + j - j % u.k + b.x];
    if (b.y != 0u) { return -v; }
    return v;
}

// where a row's trial `win` starts in its fifo
fn start_of(c: u32, win: u32) -> u32 {
    if ((state[c].flags & 1u) != 0u) { return (state[c].watch + win)*u.n - state[c].pos; }
    return (state[c].windows + win)*u.n;
}

// every trial's trellis steps as hard decisions, depunctured: dst [words, T, outs]
@compute @workgroup_size(256)
fn cut(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let at = grid(g, wg);
    let i = at % u.outs; let t = (at/u.outs) % u.T; let w = at/(u.T*u.outs);
    if (w >= arrayLength(&listed)) { return; }
    let c = listed[w];
    if (!has(c, w) || at >= arrayLength(&dst)) { return; }
    let hw = which(c, w);
    let h = hw.x; let win = hw.y;
    var v = 0.0;
    let r = rank[(t % u.steps_P)*u.outs + i];
    if (win < ready(c) && r >= 0) {
        let j = (t/u.steps_P)*per_period() + u32(r);
        v = select(1.0, -1.0, trial(c, start_of(c, win), h, j) < 0.0)*sign_[i];
    }
    dst[at] = v;
}

// the decision coded again, against what came in, a workgroup a trial: each thread takes a run of the steps, its
// coder first fed the `warm` bits before it (all the state there is; warm 0: the coder keeps more, so one thread
// takes the trial). src: the rows' values; decided: viterbi.wgsl's bits
var<workgroup> part: array<u32, 64>;

@compute @workgroup_size(64)
fn compare(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>,
           @builtin(local_invocation_index) lane: u32) {
    let w = g.y*wg.x + g.x;
    var bad = 0u;
    var c = 0xffffffffu;
    if (w < arrayLength(&listed)) { c = listed[w]; }
    if (has(c, w)) {
        let hw = which(c, w);
        let h = hw.x; let win = hw.y;
        let tw = (u.T + 31u)/32u;
        let run = select(u.T, (u.T + 63u)/64u, u.warm > 0u);
        let from_ = min(lane*run, u.T);
        let to = min(from_ + run, u.T);
        var j = from_/u.steps_P*per_period();
        for (var i = 0u; i < (from_ % u.steps_P)*u.outs; i++) { j += u32(rank[i] >= 0); }
        var coder = 0u;
        for (var t = from_ - min(from_, u.warm); t < to; t++) {
            let bit = (decided[w*tw + t/32u] >> (t % 32u)) & 1u;
            let e = next_[2u*coder + bit];
            coder = e.x;
            if (t < from_) { continue; }
            for (var i = 0u; i < u.outs; i++) {
                if (rank[(t % u.steps_P)*u.outs + i] < 0) { continue; }
                let sent = ((e.y >> i) & 1u) ^ u32(sign_[i] < 0.0);
                bad += u32(sent != u32(trial(c, start_of(c, win), h, j) < 0.0));
                j++;
            }
        }
    }
    part[lane] = bad;
    workgroupBarrier();
    if (lane == 0u && w < arrayLength(&wrong)) {
        var sum = 0u;
        for (var i = 0u; i < 64u; i++) { sum += part[i]; }
        wrong[w] = sum;
    }
}

// the rule, window by window; then what a decided row gives. compared: coded bits a window
@compute @workgroup_size(1)
fn choose(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    var s = state[c];
    let held = min(s.held + arrived[c], u.F);
    let compared = f32(u.T/u.steps_P*per_period());
    var lost = false;
    s.flags &= ~4u;
    s.out = 0u; s.drop = 0u; s.first = 0u; s.pad = 0u;
    if ((s.flags & 1u) == 0u) {
        let count_ = ready(c);
        for (var win = 0u; win < count_; win++) {
            var rates = array<f32, 64>();
            var low = 2.0;
            for (var h = 0u; h < u.H; h++) {
                rates[h] = f32(wrong[slot[c] + h*u.Wn + win])/compared;
                if (s.windows == 0u) { totals[c*u.H + h] = rates[h]; } else { totals[c*u.H + h] += rates[h]; }
                low = min(low, rates[h]);
            }
            s.windows++;
            var best = u.H;
            var other = 2.0;
            var top = 0.0;
            for (var h = 0u; h < u.H; h++) {
                if (rates[h] <= low + u.equivalent) { if (best == u.H) { best = h; } }
                else { other = min(other, rates[h]); }
                top = max(top, rates[h]);
            }
            if (u.H == 1u || (other < 2.0 && rates[best] < u.decisive*other)) {
                s.hyp = best; s.flags |= 1u; s.noise = select(top, 0.0, u.H == 1u);
                break;
            }
            if (s.windows >= u.max_windows) {
                var floor_ = totals[c*u.H];
                var high = floor_;
                for (var h = 1u; h < u.H; h++) {
                    floor_ = min(floor_, totals[c*u.H + h]);
                    high = max(high, totals[c*u.H + h]);
                }
                for (var h = 0u; h < u.H; h++) {
                    if (totals[c*u.H + h] <= floor_ + u.equivalent*f32(s.windows)) { s.hyp = h; break; }
                }
                s.flags |= 1u; s.noise = high/f32(s.windows);
                break;
            }
        }
        if ((s.flags & 1u) != 0u) { s.watch = u.check - 1u; s.fails = 0u; s.pos = 0u; s.kept = 0u; s.sent = 0u; }
        // the stream's end: the best so far
        if ((s.flags & 1u) == 0u && u.flush != 0u && held >= u.period) {
            var best = 0u;
            if (s.windows > 0u) {
                for (var h = 1u; h < u.H; h++) { if (totals[c*u.H + h] < totals[c*u.H + best]) { best = h; } }
            }
            s.hyp = best; s.flags |= 1u; s.noise = 0.0; s.pos = 0u; s.kept = 0u; s.sent = 0u;
        }
    } else {
        let count_ = ready(c);
        for (var win = 0u; win < count_; win++) {
            let bad = f32(wrong[slot[c] + win])/compared > u.lost*s.noise;
            s.fails = select(0u, s.fails + 1u, bad);
            lost = s.fails >= 2u;
            if (lost) { break; }
            s.watch = select((s.watch + 1u)/u.check*u.check + u.check - 1u, s.watch + 1u, bad);
            if (!bad) { break; }
        }
    }
    s.held = held;
    if ((s.flags & 1u) != 0u) {
        var end = held/u.k*u.k;
        // (nothing past a window that is still to be checked; at a flush, one whose period after it is not held isn't)
        let window_end = (s.watch + 1u)*u.n - s.pos;
        if (s.noise > 0.0 && (lost || u.flush == 0u || held >= window_end + u.period)) { end = min(end, window_end); }
        end = min(end, s.kept + u.cap - u.period);           // (what is over the output's room waits)
        var first = s.kept;
        if ((s.flags & 2u) == 0u) { first = max(first, min(s.hyp % u.period, end)); s.flags |= 2u; }
        s.first = first;
        s.out = end - min(first, end);
        s.sent = (s.sent + s.out) % u.period;
        if (lost) { // the search anew from here; erasures to the end of the decoder's period
            s.pad = (u.period - s.sent) % u.period;
            s.drop = end;
            s.flags = select(0u, 4u, u.flush != 0u && held > end);
            s.windows = 0u; s.fails = 0u; s.pos = 0u; s.kept = 0u; s.sent = 0u;
        } else {
            var drop = end;
            if (s.noise > 0.0) { drop = min(end, s.watch*u.n - min(s.watch*u.n, s.pos)); }
            s.drop = drop;
            s.kept = end - drop;
            s.pos += drop;
            let whole = s.pos/(u.check*u.n); // (counted from the last whole run of windows: a stream may run for ever)
            s.pos -= whole*u.check*u.n;
            s.watch -= whole*u.check;
        }
    }
    state[c] = s;
    count[c] = s.out + s.pad;
}

// the decided rows' whole symbols turned, from `from`. dst: [rows, cap]
@compute @workgroup_size(256)
fn emit(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.cap) { return; }
    let c = t/u.cap; let j = t % u.cap;
    var v = 0.0; // (past `out`: erasures)
    if (j < state[c].out) {
        let at = state[c].first + j;
        let b = turns[(state[c].hyp/u.period)*u.k + at % u.k];
        v = src[c*u.F + at - at % u.k + b.x];
        if (b.y != 0u) { v = -v; }
    }
    dst[t] = v;
}

@compute @workgroup_size(256)
fn move_down(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.F) { return; }
    let c = t/u.F; let j = t % u.F;
    if (j + state[c].drop < state[c].held) { dst[t] = src[t + state[c].drop]; }
}

@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c < u.rows) { state[c].held -= min(state[c].drop, state[c].held); }
}
