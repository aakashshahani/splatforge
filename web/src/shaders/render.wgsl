// Draw sorted splats back to front as instanced quads. Each quad spans the ellipse out to
// where its alpha falls below 1/255, and the fragment evaluates the Gaussian in
// sigma-scaled coordinates, so the falloff is exp(-0.5 |uv|^2).

struct Uniforms {
  view: mat4x4f,
  campos: vec3f,
  num_splats: u32,
  focal: vec2f,
  principal: vec2f,
  viewport: vec2f,
  sh_degree: u32,
  mode: u32,
  time: f32,
  near: f32,
  far: f32,
  splat_scale: f32,
  depth_range: vec2f,     // colormap range for the depth view
  search_mix: f32,
  search_threshold: f32,
  lines_mix: f32,
};

struct Splat2D {
  center: vec2f,
  axis1: vec2f,
  axis2: vec2f,
  color: vec2u,
};

struct Info {
  count: u32,
  num_blocks: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> splats: array<Splat2D>;
@group(0) @binding(2) var<storage, read> order: array<u32>;
@group(0) @binding(3) var<storage, read> info: Info;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) color: vec4f,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
  var out: VSOut;
  // farthest first
  let s = splats[order[info.count - 1u - ii]];
  let rg = unpack2x16float(s.color.x);
  let ba = unpack2x16float(s.color.y);
  let opacity = ba.y;

  var extent = min(3.0, sqrt(2.0 * log(max(255.0 * opacity, 1.0001))));
  if (U.mode == 1u) { extent = 1.0; }
  if (U.mode == 2u) { extent = 1.0; }

  let corner = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
  let uv = corner * extent;
  let px = s.center + uv.x * s.axis1 + uv.y * s.axis2;
  let ndc = vec2f(px.x / U.viewport.x * 2.0 - 1.0, 1.0 - px.y / U.viewport.y * 2.0);
  out.pos = vec4f(ndc, 0.0, 1.0);
  out.uv = uv;
  out.color = vec4f(rg, ba.x, opacity);
  return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
  let r2 = dot(in.uv, in.uv);
  if (U.mode == 1u) {
    // ellipsoids: each splat as a solid, softly lit disc at one sigma
    if (r2 > 1.0 || in.color.a < 0.25) { discard; }
    let shade = 0.55 + 0.45 * sqrt(1.0 - r2);
    return vec4f(in.color.rgb * shade, 1.0);
  }
  if (U.mode == 2u) {
    if (r2 > 1.0 || in.color.a < 0.3) { discard; }
    return vec4f(in.color.rgb, 1.0);
  }
  let alpha = min(0.99, in.color.a * exp(-0.5 * r2));
  if (alpha < 1.0 / 255.0) { discard; }
  return vec4f(in.color.rgb * alpha, alpha);
}
