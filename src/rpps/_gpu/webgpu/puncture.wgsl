// Where a convolutional code's stream starts, over rows of soft values, as rpps.sync.Puncture: each window of n values
// at fixed places is tried at every offset into the puncture period and every turn of the symbols: decoded
// (viterbi.wgsl), coded again and compared. A row holds its values until it decides; after that they pass, turned, the
// offset taken off once. H = P offsets x R turns, hypothesis h = turn P + offset.
struct Params { rows: u32, incap: u32, F: u32, n: u32, period: u32, k: u32, R: u32, H: u32,
                Wn: u32, T: u32, outs: u32, steps_P: u32, flush: u32, max_windows: u32, decisive: f32, equivalent: f32,
                cap: u32 };
struct State { held: u32, windows: u32, hyp: u32, flags: u32, drop: u32, out: u32, first: u32, a: u32 };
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
    if (held < u.period) { return 0u; }
    let whole = (held - u.period)/u.n;
    if (whole <= state[c].windows) { return 0u; }
    return min(min(whole, u.max_windows) - min(state[c].windows, u.max_windows), u.Wn);
}

// the rows that try windows in this call, and the dispatch sizes of their trials: cut, Viterbi, compare
@compute @workgroup_size(1)
fn plan() {
    var m = 0u;
    for (var c = 0u; c < u.rows; c++) {
        slot[c] = 0xffffffffu;
        if ((state[c].flags & 1u) == 0u && ready(c) > 0u) { slot[c] = m; m++; }
    }
    let words = m*u.H*u.Wn;
    let items = array<u32, 3>((words*u.T*u.outs + 255u)/256u, words, (words + 63u)/64u);
    for (var i = 0u; i < 3u; i++) {
        let x = min(items[i], 65535u);
        sizes[3u*i] = x;
        sizes[3u*i + 1u] = select(0u, (items[i] + x - 1u)/x, x > 0u);
        sizes[3u*i + 2u] = 1u;
    }
}

@compute @workgroup_size(256)
fn list_rows(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let c = grid(g, wg);
    if (c < u.rows && slot_of[c] != 0xffffffffu) { list_[slot_of[c]] = c; }
}

// value i of a trial's n: the window turned, then (past its end) the period after it as it came, from `offset` on
fn trial(c: u32, window: u32, h: u32, i: u32) -> f32 {
    let at = window*u.n;
    let offset = h % u.period;
    let turn = h/u.period;
    let j = offset + i;
    if (j >= u.n) { return src[c*u.F + at + j]; }
    let b = turns[turn*u.k + j % u.k];
    let v = src[c*u.F + at + j - j % u.k + b.x];
    if (b.y != 0u) { return -v; }
    return v;
}

// every trial's trellis steps as hard decisions, depunctured: dst [words, T, outs]
@compute @workgroup_size(256)
fn cut(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let at = grid(g, wg);
    let i = at % u.outs; let t = (at/u.outs) % u.T; let w = at/(u.T*u.outs);
    let s = w/(u.H*u.Wn);
    if (s >= arrayLength(&listed)) { return; }
    let c = listed[s];
    if (c >= u.rows || slot_of[c] != s || at >= arrayLength(&dst)) { return; }
    let h = (w/u.Wn) % u.H; let win = w % u.Wn;
    var v = 0.0;
    let r = rank[(t % u.steps_P)*u.outs + i];
    if (win < ready(c) && r >= 0) {
        let j = (t/u.steps_P)*per_period() + u32(r);
        v = select(1.0, -1.0, trial(c, state[c].windows + win, h, j) < 0.0)*sign_[i];
    }
    dst[at] = v;
}

// the decision coded again, against what came in. src: the rows' values; decided: viterbi.wgsl's bits
@compute @workgroup_size(64)
fn compare(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let w = g.y*wg.x*64u + g.x;
    let s = w/(u.H*u.Wn);
    if (s >= arrayLength(&listed)) { return; }
    let c = listed[s];
    if (c >= u.rows || slot_of[c] != s) { return; }
    let h = (w/u.Wn) % u.H; let win = w % u.Wn;
    if (win >= ready(c)) { wrong[w] = 0u; return; }
    let tw = (u.T + 31u)/32u;
    var coder = 0u;
    var j = 0u;
    var bad = 0u;
    for (var t = 0u; t < u.T; t++) {
        let bit = (decided[w*tw + t/32u] >> (t % 32u)) & 1u;
        let e = next_[2u*coder + bit];
        coder = e.x;
        for (var i = 0u; i < u.outs; i++) {
            if (rank[(t % u.steps_P)*u.outs + i] < 0) { continue; }
            let sent = ((e.y >> i) & 1u) ^ u32(sign_[i] < 0.0);
            bad += u32(sent != u32(trial(c, state[c].windows + win, h, j) < 0.0));
            j++;
        }
    }
    wrong[w] = bad;
}

// the rule, window by window; then what a decided row gives. compared: coded bits a window
@compute @workgroup_size(1)
fn choose(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    var s = state[c];
    let held = min(s.held + arrived[c], u.F);
    let compared = f32(u.T/u.steps_P*per_period());
    if ((s.flags & 1u) == 0u) {
        let count_ = ready(c);
        for (var win = 0u; win < count_; win++) {
            var rates = array<f32, 64>();
            var low = 2.0;
            for (var h = 0u; h < u.H; h++) {
                rates[h] = f32(wrong[(slot[c]*u.H + h)*u.Wn + win])/compared;
                if (s.windows == 0u) { totals[c*u.H + h] = rates[h]; } else { totals[c*u.H + h] += rates[h]; }
                low = min(low, rates[h]);
            }
            s.windows++;
            var best = u.H;
            var other = 2.0;
            for (var h = 0u; h < u.H; h++) {
                if (rates[h] <= low + u.equivalent) { if (best == u.H) { best = h; } }
                else { other = min(other, rates[h]); }
            }
            if (u.H == 1u || (other < 2.0 && rates[best] < u.decisive*other)) {
                s.hyp = best; s.flags |= 1u;
                break;
            }
            if (s.windows >= u.max_windows) {
                var floor_ = totals[c*u.H];
                for (var h = 1u; h < u.H; h++) { floor_ = min(floor_, totals[c*u.H + h]); }
                for (var h = 0u; h < u.H; h++) {
                    if (totals[c*u.H + h] <= floor_ + u.equivalent*f32(s.windows)) { s.hyp = h; break; }
                }
                s.flags |= 1u;
                break;
            }
        }
        // the stream's end: the best so far
        if ((s.flags & 1u) == 0u && u.flush != 0u && held >= u.period) {
            var best = 0u;
            if (s.windows > 0u) {
                for (var h = 1u; h < u.H; h++) { if (totals[c*u.H + h] < totals[c*u.H + best]) { best = h; } }
            }
            s.hyp = best; s.flags |= 1u;
        }
    }
    s.held = held;
    s.out = 0u; s.drop = 0u; s.first = 0u;
    if ((s.flags & 1u) != 0u) {
        let whole = min(held/u.k*u.k, u.cap);              // (what is over the output's room waits)
        var skip = 0u;
        if ((s.flags & 2u) == 0u) { skip = min(s.hyp % u.period, whole); s.flags |= 2u; }
        s.first = skip;
        s.out = whole - skip;
        s.drop = whole;
    }
    state[c] = s;
    count[c] = s.out;
}

// the decided rows' whole symbols turned, from `from`. dst: [rows, cap]
@compute @workgroup_size(256)
fn emit(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.cap) { return; }
    let c = t/u.cap; let j = t % u.cap;
    var v = 0.0;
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
