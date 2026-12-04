// Per-splat preprocess: decode the packed .sfg words, cull, project to a screen-space
// ellipse, evaluate view-dependent color, and append visible splats to a compact list
// with a depth key for sorting. Same projection math as the CUDA preprocess kernel.

struct Uniforms {
  view: mat4x4f,          // world -> camera (x right, y down, z forward)
  campos: vec3f,
  num_splats: u32,        // splats uploaded so far (streaming)
  focal: vec2f,
  principal: vec2f,
  viewport: vec2f,
  sh_degree: u32,
  mode: u32,              // 0 splats, 1 ellipsoids, 2 points, 3 depth
  time: f32,
  near: f32,
  far: f32,
  splat_scale: f32,
  depth_range: vec2f,     // colormap range for the depth view
  search_mix: f32,        // 0 = normal view, 1 = search highlighting fully on
  search_threshold: f32,  // relevancy at which a splat counts as a match
  lines_mix: f32,
  cull_opacity: f32,      // raised on slow GPUs to skip the faintest splats
};

struct Splat2D {
  center: vec2f,
  axis1: vec2f,
  axis2: vec2f,
  color: vec2u,           // pack2x16float(r, g), pack2x16float(b, alpha)
};

struct Info {
  count: atomic<u32>,
  num_blocks: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> packed: array<u32>;
// per chunk: 18 floats of quantization ranges, then (after all chunks) one arrival time each
@group(0) @binding(2) var<storage, read> chunks: array<f32>;
// [0] = number of codes K; [1..=K] relevancy per code (f32 bits); then u16 code per splat
@group(0) @binding(3) var<storage, read> semantic: array<u32>;
@group(0) @binding(4) var<storage, read> codebook: array<f32>;
@group(0) @binding(5) var<storage, read_write> splats: array<Splat2D>;
@group(0) @binding(6) var<storage, read_write> keys: array<u32>;
@group(0) @binding(7) var<storage, read_write> vals: array<u32>;
@group(0) @binding(8) var<storage, read_write> info: Info;

// floats per codebook entry (3 * ((file_degree + 1)^2 - 1)); 0 when the file has no SH
override CODEBOOK_STRIDE: u32 = 45u;

const NEAR_CLIP = 0.2;
const LOWPASS = 0.3;
const SH_C0 = 0.28209479177387814;
const SH_C1 = 0.4886025119029199;
const SH_C2 = array<f32, 5>(1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
                            -1.0925484305920792, 0.5462742152960396);
const SH_C3 = array<f32, 7>(-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
                            0.3731763325901154, -0.4570457994644658, 1.445305721320277,
                            -0.5900435899266435);

fn unpack_quat(w: u32) -> vec4f {
  let idx = w >> 30u;
  let s = 1.0 / sqrt(2.0);
  let a = (f32((w >> 20u) & 1023u) / 1023.0 * 2.0 - 1.0) * s;
  let b = (f32((w >> 10u) & 1023u) / 1023.0 * 2.0 - 1.0) * s;
  let c = (f32(w & 1023u) / 1023.0 * 2.0 - 1.0) * s;
  let big = sqrt(max(0.0, 1.0 - a * a - b * b - c * c));
  switch idx {
    case 0u: { return vec4f(big, a, b, c); }
    case 1u: { return vec4f(a, big, b, c); }
    case 2u: { return vec4f(a, b, big, c); }
    default: { return vec4f(a, b, c, big); }
  }
}

// rotation matrix from (w, x, y, z), as columns
fn quat_to_mat(q: vec4f) -> mat3x3f {
  let w = q.x; let x = q.y; let y = q.z; let z = q.w;
  return mat3x3f(
    vec3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
    vec3f(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
    vec3f(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)),
  );
}

fn rest(entry: u32, k: u32) -> vec3f {
  let base = entry * CODEBOOK_STRIDE + 3u * (k - 1u);
  return vec3f(codebook[base], codebook[base + 1u], codebook[base + 2u]);
}

fn sh_color(dc: vec3f, entry: u32, dir: vec3f) -> vec3f {
  var c = dc;
  let deg = U.sh_degree;
  if (deg == 0u || CODEBOOK_STRIDE == 0u) { return c; }
  let x = dir.x; let y = dir.y; let z = dir.z;
  c += SH_C1 * (-y * rest(entry, 1u) + z * rest(entry, 2u) - x * rest(entry, 3u));
  if (deg == 1u) { return c; }
  let xx = x * x; let yy = y * y; let zz = z * z;
  c += SH_C2[0] * x * y * rest(entry, 4u) + SH_C2[1] * y * z * rest(entry, 5u) +
       SH_C2[2] * (2.0 * zz - xx - yy) * rest(entry, 6u) + SH_C2[3] * x * z * rest(entry, 7u) +
       SH_C2[4] * (xx - yy) * rest(entry, 8u);
  if (deg == 2u) { return c; }
  c += SH_C3[0] * y * (3.0 * xx - yy) * rest(entry, 9u) +
       SH_C3[1] * x * y * z * rest(entry, 10u) +
       SH_C3[2] * y * (4.0 * zz - xx - yy) * rest(entry, 11u) +
       SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * rest(entry, 12u) +
       SH_C3[4] * x * (4.0 * zz - xx - yy) * rest(entry, 13u) +
       SH_C3[5] * z * (xx - yy) * rest(entry, 14u) +
       SH_C3[6] * x * (xx - 3.0 * yy) * rest(entry, 15u);
  return c;
}

fn turbo(t: f32) -> vec3f {
  // polynomial fit of the Turbo colormap
  let x = clamp(t, 0.0, 1.0);
  let r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
  let g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
  let b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
  return clamp(vec3f(r, g, b), vec3f(0.0), vec3f(1.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= U.num_splats) { return; }

  let w = i * 5u;
  let w0 = packed[w];
  let w1 = packed[w + 1u];
  let w2 = packed[w + 2u];
  let w3 = packed[w + 3u];
  let w4 = packed[w + 4u];
  let c = i / 256u;
  let h = c * 18u;

  var opacity = f32(w3 >> 24u) / 255.0;
  // each chunk fades in as it arrives
  let num_chunks = arrayLength(&chunks) / 19u;
  opacity *= smoothstep(0.0, 0.9, U.time - chunks[num_chunks * 18u + c]);
  if (opacity < max(1.0 / 255.0, U.cull_opacity)) { return; }

  let plo = vec3f(chunks[h], chunks[h + 1u], chunks[h + 2u]);
  let phi = vec3f(chunks[h + 3u], chunks[h + 4u], chunks[h + 5u]);
  let pq = vec3f(f32(w1 & 0xffffu), f32(w1 >> 16u), f32(w2 & 0xffffu)) / 65535.0;
  let pos = plo + pq * (phi - plo);

  let p = (U.view * vec4f(pos, 1.0)).xyz;
  if (p.z <= NEAR_CLIP) { return; }

  let slo = vec3f(chunks[h + 6u], chunks[h + 7u], chunks[h + 8u]);
  let shi = vec3f(chunks[h + 9u], chunks[h + 10u], chunks[h + 11u]);
  let sq = vec3f(f32(w3 & 255u), f32((w3 >> 8u) & 255u), f32((w3 >> 16u) & 255u)) / 255.0;
  let scale = exp(slo + sq * (shi - slo)) * U.splat_scale;

  let R = quat_to_mat(unpack_quat(w0));
  let M = mat3x3f(R[0] * scale.x, R[1] * scale.y, R[2] * scale.z);
  let sigma = M * transpose(M);
  let Wv = mat3x3f(U.view[0].xyz, U.view[1].xyz, U.view[2].xyz);
  let C = Wv * sigma * transpose(Wv);

  let lim = 1.3 * 0.5 * U.viewport / U.focal;
  let txy = clamp(p.xy / p.z, -lim, lim) * p.z;
  let z2 = p.z * p.z;
  let j0 = vec3f(U.focal.x / p.z, 0.0, -U.focal.x * txy.x / z2);
  let j1 = vec3f(0.0, U.focal.y / p.z, -U.focal.y * txy.y / z2);
  let a = dot(j0, C * j0) + LOWPASS;
  let b = dot(j0, C * j1);
  let d = dot(j1, C * j1) + LOWPASS;
  let det = a * d - b * b;
  if (det <= 0.0) { return; }

  let mid = 0.5 * (a + d);
  let rad = sqrt(max(0.1, mid * mid - det));
  let l1 = mid + rad;
  let l2 = max(mid - rad, 0.01);
  var v1 = vec2f(b, l1 - a);
  if (dot(v1, v1) < 1e-12) { v1 = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), a >= d); }
  v1 = normalize(v1);
  let v2 = vec2f(-v1.y, v1.x);

  let center = U.focal * p.xy / p.z + U.principal;
  // the ellipse only matters out to where alpha drops below 1/255
  let extent = min(3.0, sqrt(2.0 * log(max(255.0 * opacity, 1.0001))));
  let reach = extent * sqrt(l1);
  if (center.x + reach < 0.0 || center.x - reach > U.viewport.x ||
      center.y + reach < 0.0 || center.y - reach > U.viewport.y) { return; }

  let clo = vec3f(chunks[h + 12u], chunks[h + 13u], chunks[h + 14u]);
  let chi = vec3f(chunks[h + 15u], chunks[h + 16u], chunks[h + 17u]);
  let cq = vec3f(f32(w4 & 255u), f32((w4 >> 8u) & 255u), f32((w4 >> 16u) & 255u)) / 255.0;
  let dc = clo + cq * (chi - clo);
  let dir = normalize(pos - U.campos);
  var color = max(sh_color(dc, w2 >> 16u, dir), vec3f(0.0));

  // text search: matches glow, everything else fades back
  let num_codes = semantic[0];
  if (U.search_mix > 0.0 && num_codes > 0u) {
    let word = semantic[1u + num_codes + (i >> 1u)];
    let code = min((word >> ((i & 1u) * 16u)) & 0xffffu, num_codes - 1u);
    let score = bitcast<f32>(semantic[1u + code]);
    let hit = smoothstep(U.search_threshold, U.search_threshold + 0.05, score);
    let gray = vec3f(dot(color, vec3f(0.299, 0.587, 0.114)));
    let faded = gray * 0.32;
    let glow = mix(color, vec3f(0.949, 0.694, 0.204), 0.45) * 1.2;
    color = mix(color, mix(faded, glow, hit), U.search_mix);
    opacity *= mix(1.0, mix(0.3, 1.0, hit), U.search_mix);
  }

  var axis1 = v1 * sqrt(l1);
  var axis2 = v2 * sqrt(l2);
  if (U.mode == 2u) {
    axis1 = vec2f(1.6, 0.0);
    axis2 = vec2f(0.0, 1.6);
  }
  if (U.mode == 3u) {
    let dt = (log(p.z) - log(U.depth_range.x)) / (log(U.depth_range.y) - log(U.depth_range.x));
    color = turbo(1.0 - clamp(dt, 0.0, 1.0));
  }

  let slot = atomicAdd(&info.count, 1u);
  splats[slot] = Splat2D(center, axis1, axis2,
                         vec2u(pack2x16float(color.rg), pack2x16float(vec2f(color.b, opacity))));
  let t = clamp((log(p.z) - log(U.near)) / (log(U.far) - log(U.near)), 0.0, 1.0);
  keys[slot] = u32(t * 65535.0);
  vals[slot] = slot;
}
