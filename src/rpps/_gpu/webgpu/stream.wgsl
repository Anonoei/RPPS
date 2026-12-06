// A convolutional code's stream over rows, in blocks of D trellis steps decoded with L more either side (viterbi.wgsl
// does the blocks). A row holds its coded soft values from L steps before its next block (at the start, erasures).
struct Params { rows: u32, incap: u32, F: u32, n: u32, P: u32, per: u32, D: u32, L: u32, K: u32, cap: u32, flush: u32,
                most: u32, chunks: u32 };
struct State { held: u32, blocks: u32, out: u32, drop: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<State>;
@group(0) @binding(4) var<storage, read> arrived: array<u32>;
@group(0) @binding(5) var<storage, read> rank: array<i32>;          // [P, n]: the value's place in a period, -1 not sent
@group(0) @binding(6) var<storage, read> sign_: array<f32>;         // an inverted output's -1
@group(0) @binding(7) var<storage, read> decided: array<u32>;       // [rows K, tw]: viterbi.wgsl's bits
@group(0) @binding(8) var<storage, read_write> bits: array<u32>;    // [rows, cap], a u32 a bit
@group(0) @binding(9) var<storage, read_write> count: array<u32>;
// The blocks that are ready, packed: only they are cut and decoded
@group(0) @binding(10) var<storage, read_write> first: array<u32>;   // each row's first slot
@group(0) @binding(11) var<storage, read_write> word: array<u32>;    // slot: c K + b
@group(0) @binding(12) var<storage, read_write> sizes: array<u32>;   // dispatches: cut, then each run of `most` slots

fn grid(g: vec3<u32>, wg: vec3<u32>) -> u32 { return g.y*wg.x*256u + g.x; }

@compute @workgroup_size(256)
fn append(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.incap) { return; }
    let c = t/u.incap; let j = t % u.incap;
    if (j < arrived[c] && state[c].held + j < u.F) { dst[c*u.F + state[c].held + j] = src[t]; }
}

// how many blocks each row is ready for, and what they give
@compute @workgroup_size(64)
fn ready(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    let held = min(state[c].held + arrived[c], u.F);
    let steps = held/u.per*u.P;
    var blocks = 0u;
    var out = 0u;
    if (u.flush != 0u) {
        if (steps > u.L) { out = min(steps - u.L, u.K*u.D); blocks = (out + u.D - 1u)/u.D; }
    } else if (steps >= 2u*u.L + u.D) {
        blocks = min((steps - 2u*u.L)/u.D, u.K);
        out = blocks*u.D;
    }
    state[c] = State(held, blocks, out, blocks*u.D/u.P*u.per);
    count[c] = out;
}

// the slots, and the dispatch sizes of what works on them
@compute @workgroup_size(1)
fn plan() {
    var total = 0u;
    for (var c = 0u; c < u.rows; c++) {
        first[c] = total;
        for (var b = 0u; b < state[c].blocks; b++) { word[total] = c*u.K + b; total += 1u; }
    }
    let items = (total*(u.D + 2u*u.L)*u.n + 255u)/256u;
    for (var q = 0u; q <= u.chunks; q++) {
        var m = items;
        if (q > 0u) { m = min(total - min(total, (q - 1u)*u.most), u.most); }
        let x = min(m, 65535u);
        sizes[3u*q] = x;
        sizes[3u*q + 1u] = select(0u, (m + x - 1u)/max(x, 1u), x > 0u);
        sizes[3u*q + 2u] = 1u;
    }
}

// each ready block's trellis steps, depunctured: dst [slots, D + 2L, n]
@compute @workgroup_size(256)
fn cut(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let at = grid(g, wg);
    let T = u.D + 2u*u.L;
    let i = at % u.n; let t = (at/u.n) % T; let slot = at/(T*u.n);
    let last = first[u.rows - 1u] + state[u.rows - 1u].blocks;
    if (slot >= last) { return; }
    let c = word[slot]/u.K; let b = word[slot] % u.K;
    var v = 0.0;
    let step = b*u.D + t;
    let r = rank[(step % u.P)*u.n + i];
    if (r >= 0) {
        let j = (step/u.P)*u.per + u32(r);
        if (j < state[c].held) { v = src[c*u.F + j]*sign_[i]; }
    }
    dst[at] = v;
}

// the middle D of every block, one after another
@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.cap) { return; }
    let c = t/u.cap; let s = t % u.cap;
    var v = 0u;
    if (s < state[c].out) {
        let tw = (u.D + 2u*u.L + 31u)/32u;
        let p = s % u.D + u.L;
        v = (decided[(first[c] + s/u.D)*tw + p/32u] >> (p % 32u)) & 1u;
    }
    bits[t] = v;
}

// what each row keeps, into the other buffer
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
    if (c >= u.rows) { return; }
    state[c].held -= min(state[c].drop, state[c].held);
}
