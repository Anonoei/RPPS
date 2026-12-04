// What several shaders use (a file takes it with a line `//#include common`: Core.pipeline)
const TAU = 6.283185307179586;
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
fn wrap(x: f32, p: f32) -> f32 { return x - p*floor(x/p + 0.5); }
// the invocation's number in a dispatch of (x, y) workgroups of 256
fn grid(g: vec3<u32>, wg: vec3<u32>) -> u32 { return g.y*wg.x*256u + g.x; }
