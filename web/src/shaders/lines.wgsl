// Thin world-space lines drawn over the splats, used to show where the capture
// cameras stood. Same pinhole projection as the splats.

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
  depth_range: vec2f,
  search_mix: f32,
  search_threshold: f32,
  lines_mix: f32,
};

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> points: array<f32>;  // xyz per vertex

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) fade: f32,
};

fn cam_space(i: u32) -> vec3f {
  let w = vec3f(points[3u * i], points[3u * i + 1u], points[3u * i + 2u]);
  return (U.view * vec4f(w, 1.0)).xyz;
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VSOut {
  var out: VSOut;
  let p = cam_space(vi);
  // a line-list segment is vertices (2k, 2k+1); drop it if either end is behind the camera
  let partner = cam_space(vi ^ 1u);
  if (p.z <= 0.05 || partner.z <= 0.05) {
    out.pos = vec4f(0.0, 0.0, 2.0, 1.0);  // behind the camera: outside the clip volume
    out.fade = 0.0;
    return out;
  }
  let px = U.focal * p.xy / p.z + U.principal;
  out.pos = vec4f(px.x / U.viewport.x * 2.0 - 1.0, 1.0 - px.y / U.viewport.y * 2.0, 0.5, 1.0);
  // nearer cameras read stronger
  out.fade = clamp(1.6 - log(p.z / U.depth_range.x) * 0.45, 0.25, 1.0);
  return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
  let a = U.lines_mix * in.fade * 0.85;
  return vec4f(vec3f(0.949, 0.694, 0.204) * a, a);
}
