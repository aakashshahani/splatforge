// Per-splat preprocessing, fused: world-space Gaussian -> screen-space splat + color.
//
//   forward:  means, scales, quats, sh  ->  means2d, conics, depths, radii, colors
//   backward: the analytic chain rule of the same, one thread per splat
//
// Must match render_ref.project() + the SH color path in render_ref.render_params()
// exactly, including the frustum clamp in the projection Jacobian, the 0.3 low-pass
// filter, and the clamp of colors at zero.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

constexpr float NEAR = 0.2f;
constexpr float LOWPASS = 0.3f;

__constant__ float SH_C0 = 0.28209479177387814f;
__constant__ float SH_C1 = 0.4886025119029199f;
__constant__ float SH_C2[5] = {1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
                               -1.0925484305920792f, 0.5462742152960396f};
__constant__ float SH_C3[7] = {-0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
                               0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f,
                               -0.5900435899266435f};

struct Cam {
  float R[9];  // world -> camera rotation, row major
  float t[3];
  float pos[3];  // camera center in world space
  float fx, fy, cx, cy;
  int width, height;
};

__device__ inline void quat_to_rot(const float4 q, float* R) {
  float n = rsqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  float w = q.x * n, x = q.y * n, y = q.z * n, z = q.w * n;
  R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y);
  R[3] = 2 * (x * y + w * z); R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
  R[6] = 2 * (x * z - w * y); R[7] = 2 * (y * z + w * x); R[8] = 1 - 2 * (x * x + y * y);
}

// SH basis values and, optionally, their gradients w.r.t. the (unit) direction
__device__ inline void sh_basis(float x, float y, float z, int degree, float* Y) {
  Y[0] = SH_C0;
  if (degree < 1) return;
  Y[1] = -SH_C1 * y; Y[2] = SH_C1 * z; Y[3] = -SH_C1 * x;
  if (degree < 2) return;
  float xx = x * x, yy = y * y, zz = z * z;
  Y[4] = SH_C2[0] * x * y;
  Y[5] = SH_C2[1] * y * z;
  Y[6] = SH_C2[2] * (2 * zz - xx - yy);
  Y[7] = SH_C2[3] * x * z;
  Y[8] = SH_C2[4] * (xx - yy);
  if (degree < 3) return;
  Y[9] = SH_C3[0] * y * (3 * xx - yy);
  Y[10] = SH_C3[1] * x * y * z;
  Y[11] = SH_C3[2] * y * (4 * zz - xx - yy);
  Y[12] = SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy);
  Y[13] = SH_C3[4] * x * (4 * zz - xx - yy);
  Y[14] = SH_C3[5] * z * (xx - yy);
  Y[15] = SH_C3[6] * x * (xx - 3 * yy);
}

__device__ inline void sh_basis_grad(float x, float y, float z, int degree, float* dx, float* dy,
                                     float* dz) {
  dx[0] = dy[0] = dz[0] = 0;
  if (degree < 1) return;
  dx[1] = 0; dy[1] = -SH_C1; dz[1] = 0;
  dx[2] = 0; dy[2] = 0; dz[2] = SH_C1;
  dx[3] = -SH_C1; dy[3] = 0; dz[3] = 0;
  if (degree < 2) return;
  float xx = x * x, yy = y * y, zz = z * z;
  dx[4] = SH_C2[0] * y; dy[4] = SH_C2[0] * x; dz[4] = 0;
  dx[5] = 0; dy[5] = SH_C2[1] * z; dz[5] = SH_C2[1] * y;
  dx[6] = -2 * SH_C2[2] * x; dy[6] = -2 * SH_C2[2] * y; dz[6] = 4 * SH_C2[2] * z;
  dx[7] = SH_C2[3] * z; dy[7] = 0; dz[7] = SH_C2[3] * x;
  dx[8] = 2 * SH_C2[4] * x; dy[8] = -2 * SH_C2[4] * y; dz[8] = 0;
  if (degree < 3) return;
  dx[9] = SH_C3[0] * 6 * x * y; dy[9] = SH_C3[0] * (3 * xx - 3 * yy); dz[9] = 0;
  dx[10] = SH_C3[1] * y * z; dy[10] = SH_C3[1] * x * z; dz[10] = SH_C3[1] * x * y;
  dx[11] = SH_C3[2] * -2 * x * y; dy[11] = SH_C3[2] * (4 * zz - xx - 3 * yy);
  dz[11] = SH_C3[2] * 8 * y * z;
  dx[12] = SH_C3[3] * -6 * x * z; dy[12] = SH_C3[3] * -6 * y * z;
  dz[12] = SH_C3[3] * (6 * zz - 3 * xx - 3 * yy);
  dx[13] = SH_C3[4] * (4 * zz - 3 * xx - yy); dy[13] = SH_C3[4] * -2 * x * y;
  dz[13] = SH_C3[4] * 8 * x * z;
  dx[14] = SH_C3[5] * 2 * x * z; dy[14] = SH_C3[5] * -2 * y * z; dz[14] = SH_C3[5] * (xx - yy);
  dx[15] = SH_C3[6] * (3 * xx - 3 * yy); dy[15] = SH_C3[6] * -6 * x * y; dz[15] = 0;
}

// Shared by forward and backward: everything up to the 2D covariance.
struct Proj {
  float p[3];       // camera-space mean
  float tx, ty;     // frustum-clamped x, y used in the Jacobian
  bool clamp_x, clamp_y;
  float Rq[9];      // rotation from the quaternion
  float M[9];       // Rq * diag(s)
  float Sigma[9];   // 3D covariance
  float T[6];       // J @ W, 2x3
  float a, b, c;    // 2D covariance incl. low-pass
};

__device__ inline void project_one(const float3 m, const float3 s, const float4 q, const Cam& cam,
                                   Proj& P) {
  const float* W = cam.R;
  for (int i = 0; i < 3; i++)
    P.p[i] = W[3 * i] * m.x + W[3 * i + 1] * m.y + W[3 * i + 2] * m.z + cam.t[i];
  float z = P.p[2];

  float lim_x = 1.3f * 0.5f * cam.width / cam.fx;
  float lim_y = 1.3f * 0.5f * cam.height / cam.fy;
  float xz = P.p[0] / z, yz = P.p[1] / z;
  P.clamp_x = xz < -lim_x || xz > lim_x;
  P.clamp_y = yz < -lim_y || yz > lim_y;
  P.tx = fminf(lim_x, fmaxf(-lim_x, xz)) * z;
  P.ty = fminf(lim_y, fmaxf(-lim_y, yz)) * z;

  quat_to_rot(q, P.Rq);
  float sc[3] = {s.x, s.y, s.z};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) P.M[3 * i + j] = P.Rq[3 * i + j] * sc[j];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      float acc = 0;
      for (int k = 0; k < 3; k++) acc += P.M[3 * i + k] * P.M[3 * j + k];
      P.Sigma[3 * i + j] = acc;
    }

  float J[6] = {cam.fx / z, 0, -cam.fx * P.tx / (z * z), 0, cam.fy / z, -cam.fy * P.ty / (z * z)};
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 3; j++)
      P.T[3 * i + j] = J[3 * i] * W[j] + J[3 * i + 1] * W[3 + j] + J[3 * i + 2] * W[6 + j];

  float TS[6];  // T @ Sigma
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 3; j++) {
      float acc = 0;
      for (int k = 0; k < 3; k++) acc += P.T[3 * i + k] * P.Sigma[3 * k + j];
      TS[3 * i + j] = acc;
    }
  float cov[4];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++) {
      float acc = 0;
      for (int k = 0; k < 3; k++) acc += TS[3 * i + k] * P.T[3 * j + k];
      cov[2 * i + j] = acc;
    }
  P.a = cov[0] + LOWPASS;
  P.b = cov[1];
  P.c = cov[3] + LOWPASS;
}

__global__ void preprocess_forward_kernel(int n, const float3* __restrict__ means,
                                          const float3* __restrict__ scales,
                                          const float4* __restrict__ quats,
                                          const float* __restrict__ sh, int k_sh, int degree,
                                          Cam cam, float2* __restrict__ means2d,
                                          float* __restrict__ conics, float* __restrict__ depths,
                                          int* __restrict__ radii, float* __restrict__ colors,
                                          uint8_t* __restrict__ clamped) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  radii[i] = 0;
  means2d[i] = make_float2(0, 0);
  conics[3 * i] = conics[3 * i + 1] = conics[3 * i + 2] = 0;
  colors[3 * i] = colors[3 * i + 1] = colors[3 * i + 2] = 0;

  const float3 m = means[i];
  const float* W = cam.R;
  float z = W[6] * m.x + W[7] * m.y + W[8] * m.z + cam.t[2];
  depths[i] = z;
  if (z <= NEAR) return;

  Proj P;
  project_one(m, scales[i], quats[i], cam, P);
  float det = P.a * P.c - P.b * P.b;
  if (det <= 0) return;

  float u = cam.fx * P.p[0] / z + cam.cx;
  float v = cam.fy * P.p[1] / z + cam.cy;
  float mid = 0.5f * (P.a + P.c);
  float lam = mid + sqrtf(fmaxf(0.1f, mid * mid - det));
  float r = ceilf(3.0f * sqrtf(lam));
  if (u + r <= 0 || u - r >= cam.width || v + r <= 0 || v - r >= cam.height) return;

  radii[i] = (int)r;
  means2d[i] = make_float2(u, v);
  conics[3 * i] = P.c / det;
  conics[3 * i + 1] = -P.b / det;
  conics[3 * i + 2] = P.a / det;

  // view-dependent color
  float d[3] = {m.x - cam.pos[0], m.y - cam.pos[1], m.z - cam.pos[2]};
  float inv = rsqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  float Y[16];
  sh_basis(d[0] * inv, d[1] * inv, d[2] * inv, degree, Y);
  const int k = (degree + 1) * (degree + 1);
  const float* coeffs = sh + (size_t)i * k_sh * 3;
  for (int ch = 0; ch < 3; ch++) {
    float acc = 0;
    for (int j = 0; j < k; j++) acc += Y[j] * coeffs[3 * j + ch];
    acc += 0.5f;
    clamped[3 * i + ch] = acc < 0;
    colors[3 * i + ch] = fmaxf(acc, 0.0f);
  }
}

__global__ void preprocess_backward_kernel(
    int n, const float3* __restrict__ means, const float3* __restrict__ scales,
    const float4* __restrict__ quats, const float* __restrict__ sh, int k_sh, int degree, Cam cam,
    const int* __restrict__ radii, const uint8_t* __restrict__ clamped,
    const float2* __restrict__ g_means2d, const float* __restrict__ g_conics,
    const float* __restrict__ g_depths, const float* __restrict__ g_colors,
    float3* __restrict__ d_means, float3* __restrict__ d_scales, float4* __restrict__ d_quats,
    float* __restrict__ d_sh) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  // outputs are zero-initialized; only visible splats received gradients
  if (radii[i] <= 0) return;

  const float3 m = means[i];
  const float3 s = scales[i];
  const float4 q = quats[i];
  Proj P;
  project_one(m, s, q, cam, P);
  const float* W = cam.R;
  float z = P.p[2];
  float det = P.a * P.c - P.b * P.b;

  // dL/d(camera-space mean)
  float dp[3] = {0, 0, g_depths[i]};

  // means2d: u = fx x / z + cx, v = fy y / z + cy
  float2 gm = g_means2d[i];
  dp[0] += gm.x * cam.fx / z;
  dp[1] += gm.y * cam.fy / z;
  dp[2] += -gm.x * cam.fx * P.p[0] / (z * z) - gm.y * cam.fy * P.p[1] / (z * z);

  // conic = (c, -b, a) / det
  float gA = g_conics[3 * i], gB = g_conics[3 * i + 1], gC = g_conics[3 * i + 2];
  float a = P.a, b = P.b, c = P.c, inv_det2 = 1.0f / (det * det);
  float g_a = (-gA * c * c + gB * b * c - gC * b * b) * inv_det2;
  float g_b = (2 * gA * b * c - gB * (a * c + b * b) + 2 * gC * a * b) * inv_det2;
  float g_c = (-gA * b * b + gB * a * b - gC * a * a) * inv_det2;
  // gradient of the 2x2 covariance as computed by the reference (only [0][1] is read)
  float G[4] = {g_a, g_b, 0.0f, g_c};

  // cov2d = T Sigma T^T  ->  dSigma = T^T G T,  dT = (G + G^T) T Sigma
  float dSigma[9];
  for (int r = 0; r < 3; r++)
    for (int col = 0; col < 3; col++) {
      float acc = 0;
      for (int u = 0; u < 2; u++)
        for (int v = 0; v < 2; v++) acc += P.T[3 * u + r] * G[2 * u + v] * P.T[3 * v + col];
      dSigma[3 * r + col] = acc;
    }
  float Gs[4] = {2 * G[0], G[1] + G[2], G[1] + G[2], 2 * G[3]};
  float TS[6];
  for (int r = 0; r < 2; r++)
    for (int col = 0; col < 3; col++) {
      float acc = 0;
      for (int k = 0; k < 3; k++) acc += P.T[3 * r + k] * P.Sigma[3 * k + col];
      TS[3 * r + col] = acc;
    }
  float dT[6];
  for (int r = 0; r < 2; r++)
    for (int col = 0; col < 3; col++)
      dT[3 * r + col] = Gs[2 * r] * TS[col] + Gs[2 * r + 1] * TS[3 + col];

  // T = J W  ->  dJ = dT W^T (only the 4 non-constant entries matter)
  float dJ[6];
  for (int r = 0; r < 2; r++)
    for (int col = 0; col < 3; col++)
      dJ[3 * r + col] =
          dT[3 * r] * W[3 * col] + dT[3 * r + 1] * W[3 * col + 1] + dT[3 * r + 2] * W[3 * col + 2];

  // J = [[fx/z, 0, -fx tx/z^2], [0, fy/z, -fy ty/z^2]]
  float z2 = z * z, z3 = z2 * z;
  float d_tx = dJ[2] * (-cam.fx / z2);
  float d_ty = dJ[5] * (-cam.fy / z2);
  dp[2] += dJ[0] * (-cam.fx / z2) + dJ[4] * (-cam.fy / z2) + dJ[2] * (2 * cam.fx * P.tx / z3) +
           dJ[5] * (2 * cam.fy * P.ty / z3);
  // tx = clamp(x/z) * z: passes through to x when unclamped, else depends on z only
  if (P.clamp_x) dp[2] += d_tx * P.tx / z; else dp[0] += d_tx;
  if (P.clamp_y) dp[2] += d_ty * P.ty / z; else dp[1] += d_ty;

  // p = W m + t  ->  dm = W^T dp
  float dm[3];
  for (int j = 0; j < 3; j++) dm[j] = W[j] * dp[0] + W[3 + j] * dp[1] + W[6 + j] * dp[2];

  // Sigma = M M^T  ->  dM = (dSigma + dSigma^T) M
  float dM[9];
  for (int r = 0; r < 3; r++)
    for (int col = 0; col < 3; col++) {
      float acc = 0;
      for (int k = 0; k < 3; k++) acc += (dSigma[3 * r + k] + dSigma[3 * k + r]) * P.M[3 * k + col];
      dM[3 * r + col] = acc;
    }
  // M = Rq diag(s)
  float sc[3] = {s.x, s.y, s.z};
  float ds[3] = {0, 0, 0};
  float dR[9];
  for (int r = 0; r < 3; r++)
    for (int col = 0; col < 3; col++) {
      ds[col] += dM[3 * r + col] * P.Rq[3 * r + col];
      dR[3 * r + col] = dM[3 * r + col] * sc[col];
    }
  d_scales[i] = make_float3(ds[0], ds[1], ds[2]);

  // rotation matrix from the normalized quaternion, then through the normalization
  float qn = rsqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  float w = q.x * qn, x = q.y * qn, y = q.z * qn, zq = q.w * qn;
  float dw = 2 * (-zq * dR[1] + y * dR[2] + zq * dR[3] - x * dR[5] - y * dR[6] + x * dR[7]);
  float dx = 2 * (y * dR[1] + zq * dR[2] + y * dR[3] - 2 * x * dR[4] - w * dR[5] + zq * dR[6] +
                  w * dR[7] - 2 * x * dR[8]);
  float dy = 2 * (-2 * y * dR[0] + x * dR[1] + w * dR[2] + x * dR[3] + zq * dR[5] - w * dR[6] +
                  zq * dR[7] - 2 * y * dR[8]);
  float dz = 2 * (-2 * zq * dR[0] - w * dR[1] + x * dR[2] + w * dR[3] - 2 * zq * dR[4] +
                  y * dR[5] + x * dR[6] + y * dR[7]);
  float dot = w * dw + x * dx + y * dy + zq * dz;
  d_quats[i] = make_float4((dw - w * dot) * qn, (dx - x * dot) * qn, (dy - y * dot) * qn,
                           (dz - zq * dot) * qn);

  // color = max(0, sum_k Y_k(dir) sh_k + 0.5), dir = (m - campos) / |m - campos|
  float d[3] = {m.x - cam.pos[0], m.y - cam.pos[1], m.z - cam.pos[2]};
  float inv = rsqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  float dir[3] = {d[0] * inv, d[1] * inv, d[2] * inv};
  float gcol[3];
  for (int ch = 0; ch < 3; ch++) gcol[ch] = clamped[3 * i + ch] ? 0.0f : g_colors[3 * i + ch];

  float Y[16], Yx[16], Yy[16], Yz[16];
  sh_basis(dir[0], dir[1], dir[2], degree, Y);
  sh_basis_grad(dir[0], dir[1], dir[2], degree, Yx, Yy, Yz);
  const int k = (degree + 1) * (degree + 1);
  const float* coeffs = sh + (size_t)i * k_sh * 3;
  float* dcoeffs = d_sh + (size_t)i * k_sh * 3;
  float ddir[3] = {0, 0, 0};
  for (int j = 0; j < k; j++) {
    float proj = 0;
    for (int ch = 0; ch < 3; ch++) {
      dcoeffs[3 * j + ch] = Y[j] * gcol[ch];
      proj += coeffs[3 * j + ch] * gcol[ch];
    }
    ddir[0] += proj * Yx[j];
    ddir[1] += proj * Yy[j];
    ddir[2] += proj * Yz[j];
  }
  float dd = dir[0] * ddir[0] + dir[1] * ddir[1] + dir[2] * ddir[2];
  for (int j = 0; j < 3; j++) dm[j] += (ddir[j] - dir[j] * dd) * inv;

  d_means[i] = make_float3(dm[0], dm[1], dm[2]);
}

static Cam make_cam(torch::Tensor R, torch::Tensor t, torch::Tensor pos, double fx, double fy,
                    double cx, double cy, int64_t width, int64_t height) {
  auto Rc = R.to(torch::kCPU, torch::kFloat32).contiguous();
  auto tc = t.to(torch::kCPU, torch::kFloat32).contiguous();
  auto pc = pos.to(torch::kCPU, torch::kFloat32).contiguous();
  Cam cam;
  for (int i = 0; i < 9; i++) cam.R[i] = Rc.data_ptr<float>()[i];
  for (int i = 0; i < 3; i++) {
    cam.t[i] = tc.data_ptr<float>()[i];
    cam.pos[i] = pc.data_ptr<float>()[i];
  }
  cam.fx = fx; cam.fy = fy; cam.cx = cx; cam.cy = cy;
  cam.width = width; cam.height = height;
  return cam;
}

std::vector<torch::Tensor> preprocess_forward(torch::Tensor means, torch::Tensor scales,
                                              torch::Tensor quats, torch::Tensor sh,
                                              torch::Tensor R, torch::Tensor t, torch::Tensor pos,
                                              double fx, double fy, double cx, double cy,
                                              int64_t width, int64_t height, int64_t degree) {
  TORCH_CHECK(means.is_cuda() && means.is_contiguous() && scales.is_contiguous() &&
              quats.is_contiguous() && sh.is_contiguous(), "inputs must be contiguous CUDA");
  const at::cuda::OptionalCUDAGuard guard(device_of(means));
  const int n = means.size(0);
  const int k_sh = sh.size(1);
  TORCH_CHECK((degree + 1) * (degree + 1) <= k_sh, "not enough SH coefficients for degree");
  Cam cam = make_cam(R, t, pos, fx, fy, cx, cy, width, height);
  auto f = means.options();
  auto means2d = torch::empty({n, 2}, f);
  auto conics = torch::empty({n, 3}, f);
  auto depths = torch::empty({n}, f);
  auto radii = torch::empty({n}, f.dtype(torch::kInt32));
  auto colors = torch::empty({n, 3}, f);
  auto clamped = torch::empty({n, 3}, f.dtype(torch::kUInt8));
  if (n > 0) {
    preprocess_forward_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        n, (float3*)means.data_ptr<float>(), (float3*)scales.data_ptr<float>(),
        (float4*)quats.data_ptr<float>(), sh.data_ptr<float>(), k_sh, degree, cam,
        (float2*)means2d.data_ptr<float>(), conics.data_ptr<float>(), depths.data_ptr<float>(),
        radii.data_ptr<int>(), colors.data_ptr<float>(), clamped.data_ptr<uint8_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {means2d, conics, depths, radii, colors, clamped};
}

std::vector<torch::Tensor> preprocess_backward(
    torch::Tensor means, torch::Tensor scales, torch::Tensor quats, torch::Tensor sh,
    torch::Tensor R, torch::Tensor t, torch::Tensor pos, double fx, double fy, double cx,
    double cy, int64_t width, int64_t height, int64_t degree, torch::Tensor radii,
    torch::Tensor clamped, torch::Tensor g_means2d, torch::Tensor g_conics,
    torch::Tensor g_depths, torch::Tensor g_colors) {
  const at::cuda::OptionalCUDAGuard guard(device_of(means));
  const int n = means.size(0);
  const int k_sh = sh.size(1);
  Cam cam = make_cam(R, t, pos, fx, fy, cx, cy, width, height);
  auto d_means = torch::zeros_like(means);
  auto d_scales = torch::zeros_like(scales);
  auto d_quats = torch::zeros_like(quats);
  auto d_sh = torch::zeros_like(sh);
  if (n > 0) {
    preprocess_backward_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        n, (float3*)means.data_ptr<float>(), (float3*)scales.data_ptr<float>(),
        (float4*)quats.data_ptr<float>(), sh.data_ptr<float>(), k_sh, degree, cam,
        radii.data_ptr<int>(), clamped.data_ptr<uint8_t>(),
        (float2*)g_means2d.data_ptr<float>(), g_conics.data_ptr<float>(),
        g_depths.data_ptr<float>(), g_colors.data_ptr<float>(), (float3*)d_means.data_ptr<float>(),
        (float3*)d_scales.data_ptr<float>(), (float4*)d_quats.data_ptr<float>(),
        d_sh.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {d_means, d_scales, d_quats, d_sh};
}
