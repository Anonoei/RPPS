// Rows mapped item by item (map.py)
//#include common
struct Params { n: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> llr: array<f32>;
@group(0) @binding(2) var<storage, read_write> bits: array<u32>;

// the hard decision of each LLR (log P0/P1): 1 below 0
@compute @workgroup_size(256)
fn hard(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.n) { return; }
    bits[t] = u32(llr[t] < 0.0);
}
