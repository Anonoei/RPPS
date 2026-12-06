// Samples as they arrive (any complex format of whole-byte or 4-bit values) into complex floats:
// (value - zero)/scale. kind: 0 unsigned, 1 two's complement, 2 float.
struct Params { total: u32, kind: u32, bits: u32, big: u32, scale: f32, zero: f32, a: u32, b: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<vec2<f32>>;

fn swap(v: u32) -> u32 { return (v << 24u) | ((v & 0xff00u) << 8u) | ((v >> 8u) & 0xff00u) | (v >> 24u); }

// the 32-bit word i, in this machine's order for 32 and 64-bit values
fn word(i: u32) -> u32 { if (u.big != 0u) { return swap(raw[i]); } return raw[i]; }

// value i of the stream
fn value(i: u32) -> f32 {
    var v = 0u;
    if (u.bits == 4u) {                 // I in a byte's high nibble, Q in its low
        let b = (raw[i >> 3u] >> (8u*((i >> 1u) & 3u))) & 255u;
        v = select(b & 15u, b >> 4u, (i & 1u) == 0u);
    } else if (u.bits == 8u) {
        v = (raw[i >> 2u] >> (8u*(i & 3u))) & 255u;
    } else if (u.bits == 16u) {
        v = (raw[i >> 1u] >> (16u*(i & 1u))) & 0xffffu;
        if (u.big != 0u) { v = ((v & 255u) << 8u) | (v >> 8u); }
    } else if (u.bits == 32u) {
        v = word(i);
    } else {                            // a 64-bit float, to the 32-bit one below
        let lo = word(select(2u*i, 2u*i + 1u, u.big != 0u));
        let hi = word(select(2u*i + 1u, 2u*i, u.big != 0u));
        let e = i32((hi >> 20u) & 0x7ffu) - 1023;
        if (e < -126) { return 0.0; }
        let m = ((hi & 0xfffffu) << 3u) | (lo >> 29u);
        return bitcast<f32>((hi & 0x80000000u) | (u32(clamp(e + 127, 0, 254)) << 23u) | m);
    }
    if (u.kind == 2u) {
        if (u.bits == 16u) { return unpack2x16float(v).x; }
        return bitcast<f32>(v);
    }
    var number = f32(v);
    if (u.kind == 1u) {
        if (u.bits < 32u) { number = f32(bitcast<i32>(v << (32u - u.bits)) >> (32u - u.bits)); }
        else { number = f32(bitcast<i32>(v)); }
    }
    return (number - u.zero)/u.scale;
}

@compute @workgroup_size(256)
fn convert(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = g.y*wg.x*256u + g.x;
    if (t >= u.total) { return; }
    y[t] = vec2<f32>(value(2u*t), value(2u*t + 1u));
}
