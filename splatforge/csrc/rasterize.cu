// Tile-based Gaussian splat rasterizer: forward and backward passes.
//
// Semantics match splatforge/render_ref.py exactly (see the docstring there):
// tile binning by 3-sigma bounding box, front-to-back blending sorted by depth,
// alpha = min(0.99, o * exp(power)), skip alpha < 1/255, stop before T < 1e-4,
// pixel centers at (x + 0.5, y + 0.5).
//
// Pipeline (forward):
//   1. count_tiles      one thread per splat, how many tiles its bbox touches
//   2. inclusive scan   -> write offsets for each splat
//   3. emit_keys        one (tile << 32 | depth bits) key per (splat, tile) pair
//   4. radix sort       keys sorted by tile, then by depth within a tile
//   5. tile_ranges      [start, end) into the sorted list for every tile
//   6. render_forward   one 16x16 block per tile, splats streamed through shared memory
//
// The backward pass walks each pixel's list back to front, rebuilding transmittance by
// division and the "color behind" term recursively, so nothing per-splat-per-pixel is
// stored between passes: only the final transmittance and the last contributor index.

#include <torch/extension.h>
#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

namespace cg = cooperative_groups;

constexpr int TILE = 16;
constexpr int BLOCK = TILE * TILE;
constexpr float ALPHA_MIN = 1.0f / 255.0f;
constexpr float ALPHA_MAX = 0.99f;
constexpr float T_MIN = 1e-4f;

// features blended per pixel: r, g, b, then depth. Accumulated alpha is 1 - T.
constexpr int NC = 3;

#define CHECK_INPUT(x)                                                        \
  TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor");                    \
  TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")

__device__ inline void tile_rect(float2 p, int r, int tiles_x, int tiles_y, int2& lo, int2& hi) {
  lo.x = min(tiles_x, max(0, (int)floorf((p.x - r) / TILE)));
  hi.x = min(tiles_x, max(0, (int)ceilf((p.x + r) / TILE)));
  lo.y = min(tiles_y, max(0, (int)floorf((p.y - r) / TILE)));
  hi.y = min(tiles_y, max(0, (int)ceilf((p.y + r) / TILE)));
}

__global__ void count_tiles_kernel(int n, const float2* __restrict__ xy,
                                   const int* __restrict__ radii, int tiles_x, int tiles_y,
                                   int* __restrict__ counts) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int r = radii[i];
  if (r <= 0) { counts[i] = 0; return; }
  int2 lo, hi;
  tile_rect(xy[i], r, tiles_x, tiles_y, lo, hi);
  counts[i] = max(0, hi.x - lo.x) * max(0, hi.y - lo.y);
}

__global__ void emit_keys_kernel(int n, const float2* __restrict__ xy,
                                 const float* __restrict__ depths, const int* __restrict__ radii,
                                 const int* __restrict__ offsets, int tiles_x, int tiles_y,
                                 uint64_t* __restrict__ keys, int32_t* __restrict__ values) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || radii[i] <= 0) return;
  int2 lo, hi;
  tile_rect(xy[i], radii[i], tiles_x, tiles_y, lo, hi);
  int off = i == 0 ? 0 : offsets[i - 1];
  // depth > NEAR > 0, so its IEEE bits sort in the same order as its value
  uint64_t dbits = (uint64_t)__float_as_uint(depths[i]);
  for (int y = lo.y; y < hi.y; y++) {
    for (int x = lo.x; x < hi.x; x++) {
      keys[off] = ((uint64_t)(y * tiles_x + x) << 32) | dbits;
      values[off] = i;
      off++;
    }
  }
}

__global__ void tile_ranges_kernel(int m, const uint64_t* __restrict__ keys,
                                   int2* __restrict__ ranges) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  int tile = (int)(keys[i] >> 32);
  if (i == 0) {
    ranges[tile].x = 0;
  } else {
    int prev = (int)(keys[i - 1] >> 32);
    if (tile != prev) {
      ranges[prev].y = i;
      ranges[tile].x = i;
    }
  }
  if (i == m - 1) ranges[tile].y = m;
}

__global__ void __launch_bounds__(BLOCK)
render_forward_kernel(const int2* __restrict__ ranges, const int32_t* __restrict__ point_list,
                      int width, int height, const float2* __restrict__ xy,
                      const float* __restrict__ conics, const float* __restrict__ opacities,
                      const float* __restrict__ colors, const float* __restrict__ depths,
                      const float* __restrict__ bg, float* __restrict__ out_rgb,
                      float* __restrict__ out_alpha, float* __restrict__ out_depth,
                      float* __restrict__ final_T, int32_t* __restrict__ n_contrib) {
  auto block = cg::this_thread_block();
  const int tiles_x = (width + TILE - 1) / TILE;
  const int tile = blockIdx.y * tiles_x + blockIdx.x;
  const int px = blockIdx.x * TILE + threadIdx.x;
  const int py = blockIdx.y * TILE + threadIdx.y;
  const bool inside = px < width && py < height;
  const int pix = py * width + px;
  const float2 pf = {px + 0.5f, py + 0.5f};

  const int2 range = ranges[tile];
  const int rounds = (range.y - range.x + BLOCK - 1) / BLOCK;
  int todo = range.y - range.x;

  __shared__ float2 s_xy[BLOCK];
  __shared__ float4 s_conic_o[BLOCK];
  __shared__ float4 s_color_d[BLOCK];

  bool done = !inside;
  float T = 1.0f;
  float C[NC] = {0.0f, 0.0f, 0.0f};
  float D = 0.0f;
  int contributor = 0, last_contributor = 0;

  for (int r = 0; r < rounds; r++, todo -= BLOCK) {
    // the whole block stops once every pixel in it is saturated
    if (__syncthreads_count(done) == BLOCK) break;

    int k = range.x + r * BLOCK + block.thread_rank();
    if (k < range.y) {
      int id = point_list[k];
      s_xy[block.thread_rank()] = xy[id];
      s_conic_o[block.thread_rank()] =
          make_float4(conics[3 * id], conics[3 * id + 1], conics[3 * id + 2], opacities[id]);
      s_color_d[block.thread_rank()] =
          make_float4(colors[3 * id], colors[3 * id + 1], colors[3 * id + 2], depths[id]);
    }
    block.sync();

    for (int j = 0; !done && j < min(BLOCK, todo); j++) {
      contributor++;
      float2 d = {pf.x - s_xy[j].x, pf.y - s_xy[j].y};
      float4 co = s_conic_o[j];
      float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
      if (power > 0.0f) continue;
      float alpha = fminf(ALPHA_MAX, co.w * __expf(power));
      if (alpha < ALPHA_MIN) continue;
      float test_T = T * (1.0f - alpha);
      if (test_T < T_MIN) { done = true; continue; }
      float w = alpha * T;
      float4 cd = s_color_d[j];
      C[0] += w * cd.x;
      C[1] += w * cd.y;
      C[2] += w * cd.z;
      D += w * cd.w;
      T = test_T;
      last_contributor = contributor;
    }
  }

  if (inside) {
    for (int c = 0; c < NC; c++) out_rgb[3 * pix + c] = C[c] + T * bg[c];
    out_alpha[pix] = 1.0f - T;
    out_depth[pix] = D;
    final_T[pix] = T;
    n_contrib[pix] = last_contributor;
  }
}

__global__ void __launch_bounds__(BLOCK)
render_backward_kernel(const int2* __restrict__ ranges, const int32_t* __restrict__ point_list,
                       int width, int height, const float2* __restrict__ xy,
                       const float* __restrict__ conics, const float* __restrict__ opacities,
                       const float* __restrict__ colors, const float* __restrict__ depths,
                       const float* __restrict__ bg, const float* __restrict__ final_T,
                       const int32_t* __restrict__ n_contrib, const float* __restrict__ g_rgb,
                       const float* __restrict__ g_alpha, const float* __restrict__ g_depth,
                       float2* __restrict__ d_xy, float* __restrict__ d_conics,
                       float* __restrict__ d_opacities, float* __restrict__ d_colors,
                       float* __restrict__ d_depths) {
  auto block = cg::this_thread_block();
  const int tiles_x = (width + TILE - 1) / TILE;
  const int tile = blockIdx.y * tiles_x + blockIdx.x;
  const int px = blockIdx.x * TILE + threadIdx.x;
  const int py = blockIdx.y * TILE + threadIdx.y;
  const bool inside = px < width && py < height;
  const int pix = py * width + px;
  const float2 pf = {px + 0.5f, py + 0.5f};

  const int2 range = ranges[tile];
  const int rounds = (range.y - range.x + BLOCK - 1) / BLOCK;
  int todo = range.y - range.x;

  __shared__ int s_id[BLOCK];
  __shared__ float2 s_xy[BLOCK];
  __shared__ float4 s_conic_o[BLOCK];
  __shared__ float4 s_color_d[BLOCK];

  bool done = !inside;
  float T = inside ? final_T[pix] : 0.0f;
  int contributor = todo;
  const int last_contributor = inside ? n_contrib[pix] : 0;

  // Upstream gradient of the blended features (r, g, b, alpha, depth)
  float gC[NC] = {0, 0, 0}, gA = 0, gD = 0;
  if (inside) {
    for (int c = 0; c < NC; c++) gC[c] = g_rgb[3 * pix + c];
    gA = g_alpha[pix];
    gD = g_depth[pix];
  }

  // What lies behind the current splat, as seen from just in front of it. Starts as the
  // background (alpha and depth channels have a zero background).
  float accC[NC] = {bg[0], bg[1], bg[2]};
  float accA = 0.0f, accD = 0.0f;
  float prev_alpha = 0.0f;
  float prevC[NC] = {0, 0, 0}, prevD = 0.0f;

  for (int r = 0; r < rounds; r++, todo -= BLOCK) {
    // skip_all only once every pixel's list is exhausted (all walked back past index 0)
    block.sync();
    int k = range.y - r * BLOCK - block.thread_rank() - 1;
    if (k >= range.x) {
      int id = point_list[k];
      s_id[block.thread_rank()] = id;
      s_xy[block.thread_rank()] = xy[id];
      s_conic_o[block.thread_rank()] =
          make_float4(conics[3 * id], conics[3 * id + 1], conics[3 * id + 2], opacities[id]);
      s_color_d[block.thread_rank()] =
          make_float4(colors[3 * id], colors[3 * id + 1], colors[3 * id + 2], depths[id]);
    }
    block.sync();

    // Every thread walks every entry so the warp stays converged; threads with nothing to
    // add contribute zeros. Gradients for a splat are then summed across the warp with
    // shuffles and written by one lane, instead of 32 lanes contending on the same atomics.
    const int count = min(BLOCK, todo);
    for (int j = 0; j < count; j++) {
      contributor--;
      bool active = !done && contributor < last_contributor;

      float2 d = {pf.x - s_xy[j].x, pf.y - s_xy[j].y};
      float4 co = s_conic_o[j];
      float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
      float G = __expf(power);
      float raw = co.w * G;
      float alpha = fminf(ALPHA_MAX, raw);
      active = active && power <= 0.0f && alpha >= ALPHA_MIN;

      // gradient slots: color r g b, depth, opacity, mean x y, conic a b c
      float g[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
      if (active) {
        T = T / (1.0f - alpha);  // transmittance in front of this splat

        for (int c = 0; c < NC; c++) accC[c] = prev_alpha * prevC[c] + (1.0f - prev_alpha) * accC[c];
        accA = prev_alpha + (1.0f - prev_alpha) * accA;
        accD = prev_alpha * prevD + (1.0f - prev_alpha) * accD;

        float4 cd = s_color_d[j];
        float col[NC] = {cd.x, cd.y, cd.z};
        float w = alpha * T;

        float dL_dalpha = 0.0f;
        for (int c = 0; c < NC; c++) {
          dL_dalpha += (col[c] - accC[c]) * gC[c];
          g[c] = w * gC[c];
        }
        dL_dalpha += (1.0f - accA) * gA;
        dL_dalpha += (cd.w - accD) * gD;
        dL_dalpha *= T;
        g[3] = w * gD;

        prev_alpha = alpha;
        for (int c = 0; c < NC; c++) prevC[c] = col[c];
        prevD = cd.w;

        // alpha = min(0.99, o * G): no gradient through the clamp
        if (raw <= ALPHA_MAX) {
          float dL_dpower = G * co.w * dL_dalpha;
          g[4] = G * dL_dalpha;
          // power = -0.5 (a dx^2 + c dy^2) - b dx dy, with d = pixel - mean
          g[5] = dL_dpower * (co.x * d.x + co.y * d.y);
          g[6] = dL_dpower * (co.z * d.y + co.y * d.x);
          g[7] = -0.5f * d.x * d.x * dL_dpower;
          g[8] = -d.x * d.y * dL_dpower;
          g[9] = -0.5f * d.y * d.y * dL_dpower;
        }
      }

      if (!__any_sync(0xffffffffu, active)) continue;
      for (int k = 0; k < 10; k++) {
        for (int off = 16; off > 0; off >>= 1) g[k] += __shfl_down_sync(0xffffffffu, g[k], off);
      }
      if ((block.thread_rank() & 31) == 0) {
        int id = s_id[j];
        for (int c = 0; c < NC; c++) atomicAdd(&d_colors[3 * id + c], g[c]);
        atomicAdd(&d_depths[id], g[3]);
        atomicAdd(&d_opacities[id], g[4]);
        atomicAdd(&d_xy[id].x, g[5]);
        atomicAdd(&d_xy[id].y, g[6]);
        for (int c = 0; c < 3; c++) atomicAdd(&d_conics[3 * id + c], g[7 + c]);
      }
    }
  }
}

static inline int blocks_for(int n, int threads) { return (n + threads - 1) / threads; }

std::vector<torch::Tensor> rasterize_forward(torch::Tensor means2d, torch::Tensor conics,
                                             torch::Tensor colors, torch::Tensor opacities,
                                             torch::Tensor depths, torch::Tensor radii,
                                             int64_t width, int64_t height, torch::Tensor bg) {
  CHECK_INPUT(means2d); CHECK_INPUT(conics); CHECK_INPUT(colors);
  CHECK_INPUT(opacities); CHECK_INPUT(depths); CHECK_INPUT(radii); CHECK_INPUT(bg);
  TORCH_CHECK(means2d.scalar_type() == torch::kFloat32, "float32 only");
  TORCH_CHECK(radii.scalar_type() == torch::kInt32, "radii must be int32");

  const at::cuda::OptionalCUDAGuard guard(device_of(means2d));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int n = means2d.size(0);
  const int tiles_x = (width + TILE - 1) / TILE;
  const int tiles_y = (height + TILE - 1) / TILE;
  const int num_tiles = tiles_x * tiles_y;
  auto opts_f = means2d.options();
  auto opts_i = means2d.options().dtype(torch::kInt32);

  auto rgb = torch::empty({height, width, 3}, opts_f);
  auto alpha = torch::empty({height, width}, opts_f);
  auto depth = torch::empty({height, width}, opts_f);
  auto final_T = torch::empty({height, width}, opts_f);
  auto n_contrib = torch::empty({height, width}, opts_i);
  auto ranges = torch::zeros({num_tiles, 2}, opts_i);

  auto counts = torch::empty({n}, opts_i);
  if (n > 0) {
    count_tiles_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(
        n, (float2*)means2d.data_ptr<float>(), radii.data_ptr<int>(), tiles_x, tiles_y,
        counts.data_ptr<int>());
  }
  auto offsets = torch::cumsum(counts, 0, torch::kInt32);
  const int m = n > 0 ? offsets[-1].item<int>() : 0;

  auto keys = torch::empty({m}, opts_f.dtype(torch::kInt64));
  auto vals = torch::empty({m}, opts_i);
  auto keys_sorted = torch::empty({m}, opts_f.dtype(torch::kInt64));
  auto point_list = torch::empty({m}, opts_i);

  if (m > 0) {
    emit_keys_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(
        n, (float2*)means2d.data_ptr<float>(), depths.data_ptr<float>(), radii.data_ptr<int>(),
        offsets.data_ptr<int>(), tiles_x, tiles_y, (uint64_t*)keys.data_ptr<int64_t>(),
        vals.data_ptr<int32_t>());

    // only sort as many high bits as there are tiles
    int tile_bits = 1;
    while ((1 << tile_bits) < num_tiles) tile_bits++;
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, (uint64_t*)keys.data_ptr<int64_t>(),
                                    (uint64_t*)keys_sorted.data_ptr<int64_t>(),
                                    vals.data_ptr<int32_t>(), point_list.data_ptr<int32_t>(), m,
                                    0, 32 + tile_bits, stream);
    auto temp = torch::empty({(int64_t)temp_bytes}, opts_f.dtype(torch::kUInt8));
    cub::DeviceRadixSort::SortPairs(temp.data_ptr(), temp_bytes,
                                    (uint64_t*)keys.data_ptr<int64_t>(),
                                    (uint64_t*)keys_sorted.data_ptr<int64_t>(),
                                    vals.data_ptr<int32_t>(), point_list.data_ptr<int32_t>(), m,
                                    0, 32 + tile_bits, stream);

    tile_ranges_kernel<<<blocks_for(m, 256), 256, 0, stream>>>(
        m, (uint64_t*)keys_sorted.data_ptr<int64_t>(), (int2*)ranges.data_ptr<int>());
  }

  dim3 grid(tiles_x, tiles_y), threads(TILE, TILE);
  render_forward_kernel<<<grid, threads, 0, stream>>>(
      (int2*)ranges.data_ptr<int>(), point_list.data_ptr<int32_t>(), width, height,
      (float2*)means2d.data_ptr<float>(), conics.data_ptr<float>(), opacities.data_ptr<float>(),
      colors.data_ptr<float>(), depths.data_ptr<float>(), bg.data_ptr<float>(),
      rgb.data_ptr<float>(), alpha.data_ptr<float>(), depth.data_ptr<float>(),
      final_T.data_ptr<float>(), n_contrib.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return {rgb, alpha, depth, final_T, n_contrib, point_list, ranges};
}

std::vector<torch::Tensor> rasterize_backward(
    torch::Tensor means2d, torch::Tensor conics, torch::Tensor colors, torch::Tensor opacities,
    torch::Tensor depths, torch::Tensor bg, torch::Tensor point_list, torch::Tensor ranges,
    torch::Tensor final_T, torch::Tensor n_contrib, int64_t width, int64_t height,
    torch::Tensor g_rgb, torch::Tensor g_alpha, torch::Tensor g_depth) {
  CHECK_INPUT(g_rgb); CHECK_INPUT(g_alpha); CHECK_INPUT(g_depth);
  const at::cuda::OptionalCUDAGuard guard(device_of(means2d));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int n = means2d.size(0);
  const int tiles_x = (width + TILE - 1) / TILE;
  const int tiles_y = (height + TILE - 1) / TILE;

  auto d_xy = torch::zeros({n, 2}, means2d.options());
  auto d_conics = torch::zeros({n, 3}, means2d.options());
  auto d_opac = torch::zeros({n}, means2d.options());
  auto d_colors = torch::zeros({n, 3}, means2d.options());
  auto d_depths = torch::zeros({n}, means2d.options());

  dim3 grid(tiles_x, tiles_y), threads(TILE, TILE);
  render_backward_kernel<<<grid, threads, 0, stream>>>(
      (int2*)ranges.data_ptr<int>(), point_list.data_ptr<int32_t>(), width, height,
      (float2*)means2d.data_ptr<float>(), conics.data_ptr<float>(), opacities.data_ptr<float>(),
      colors.data_ptr<float>(), depths.data_ptr<float>(), bg.data_ptr<float>(),
      final_T.data_ptr<float>(), n_contrib.data_ptr<int32_t>(), g_rgb.data_ptr<float>(),
      g_alpha.data_ptr<float>(), g_depth.data_ptr<float>(), (float2*)d_xy.data_ptr<float>(),
      d_conics.data_ptr<float>(), d_opac.data_ptr<float>(), d_colors.data_ptr<float>(),
      d_depths.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return {d_xy, d_conics, d_colors, d_opac, d_depths};
}
