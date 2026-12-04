# splatforge

**Photoreal 3D scenes from ordinary photos, with every layer written from scratch:** a
training loop on hand-written CUDA kernels, a compressed streaming format, and a WebGPU
renderer that draws the result live in your browser. It trains on a laptop GPU with 4 GB
of memory, and you can search the scenes with words.

**[splatforge3d.vercel.app](https://splatforge3d.vercel.app)**: the live site and viewer
(needs WebGPU: current Chrome or Edge, or Safari 26+).

![Flying through the Truck scene in the browser viewer](assets/flythrough.webp)

<sub>Rendered live by the WebGPU viewer, not a video of the original footage.</sub>

## What this is

[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) (Kerbl
et al., SIGGRAPH 2023) represents a scene as millions of small, semi-transparent, colored
blobs. Starting from a sparse point cloud, training renders the blobs from the exact spot
each photo was taken, compares the result with the photo, and moves, reshapes, recolors,
splits and deletes blobs to close the gap. Once trained, the scene renders from any
viewpoint in real time.

splatforge reimplements that pipeline without using the reference code or any splatting
library:

- **A differentiable rasterizer in CUDA.** Tile binning, a GPU radix sort, front-to-back
  blending, and a hand-derived backward pass that recomputes transparency by division
  instead of storing per-pixel lists.
- **A fused per-splat kernel** for projection, 3D covariance and spherical-harmonic color,
  with its analytic backward pass.
- **Adaptive density control** (clone, split, prune) that carries the optimizer state
  through every change.
- **A PyTorch reference renderer** the CUDA kernels are tested against: forward to ~1e-7,
  every gradient to ~1e-6.
- **A streaming web format** about 13× smaller than the trained PLY.
- **A WebGPU viewer** with its own GPU radix sort, written in WGSL.
- **Text search:** every splat carries a CLIP embedding, lifted onto the splats through
  the rasterizer's own backward pass.

## Results

Scored on held-out photos (every 8th image, as in the paper) after 30,000 steps on an
NVIDIA GeForce GTX 1650 (4 GB). Paper numbers are the authors' per-scene results from
Tables 7 and 8 of [arXiv:2308.04079](https://arxiv.org/abs/2308.04079), trained on an
A6000.

<!-- results:start -->
| Scene | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Paper PSNR | Paper SSIM | Training | Splats | Download |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Truck <sub>Tanks and Temples</sub> | **25.46** | **0.886** | 0.176 | 25.19 | 0.879 | 121 min | 1.87M | 35.3 MB |
<!-- results:end -->

![A held-out photo next to the render from the same camera](assets/compare.jpg)

<sub>Left: a photo the model never saw. Right: splatforge's render from the same camera.</sub>

### One finding worth knowing

The reference implementation tracks each splat's largest on-screen radius so it can prune
splats that grow too big, but it resets that tracker inside densification, right before
pruning reads it, so the rule never fires. An implementation that tracks the radius
correctly prunes large, legitimate splats (ground near the camera, sky) and loses quality:
on Truck at step 7,000, **21.57 dB with the rule, 23.85 dB without** (paper: 23.51).
splatforge matches the reference's effective behavior by default
(`DensifyConfig.prune_screen`).

## Watch it learn

![Training timelapse: the scene condensing out of a sparse point cloud](assets/timelapse.webp)

## Search the scene with words

![Searching the Truck scene](assets/search.webp)

Segment Anything proposes object masks in each training photo and CLIP embeds every
object (background greyed out), blended with CLIP embeddings of a pyramid of overlapping
crops for context. Those 2D features are then **lifted onto the splats with no training at
all**: for a fixed view,
the rasterizer's backward pass returns, for every splat *i*,

$$\frac{\partial}{\partial c_i} \sum_p g_p \cdot C_p = \sum_p w_{ip}\, g_p$$

where $w_{ip}$ is the splat's blending weight at pixel $p$. Feeding the feature maps in as
$g$ (and a map of ones for the normalizer) gives every splat the weighted average of the
features it covers. A k-means codebook then reduces each splat to a 2-byte code. In the
browser, a query is embedded by CLIP's text tower (loaded on demand) and scored against
the codebook with LERF-style relevancy; matching splats glow and the rest fade back.

## Performance

A full training step (render, loss, backward, Adam) on the trained Truck scene:

<!-- perf:start -->
| Version | ms / step | Speedup |
|---|---:|---:|
| CUDA rasterizer, PyTorch autograd for projection and color | 1156 | 1.0× |
| Fused projection, shape and color kernel | 206 | 5.6× |
| Warp-level gradient reduction | 172 | 6.7× |

<sub>One full training step (render, loss, backward, optimizer) on 1.78 million splats at 979×546, averaged over 40 steps on an NVIDIA GeForce GTX 1650.</sub>
<!-- perf:end -->

The first version used the CUDA rasterizer but computed projection and color with PyTorch
operations, which launched hundreds of small kernels per step. The second fuses all of it
into one kernel per splat with a hand-derived backward pass. The third sums each splat's
gradients across the 32 threads of a warp before writing, since all 32 hit the same splat
at the same time.

## How the pieces fit

```
photos ──► COLMAP cameras + sparse points
            │
            ▼
       Gaussians.from_points ──► train.py ◄──────────────┐
            │                      │  render (CUDA)       │ Adam + clone / split / prune
            │                      ▼                      │
            │                 loss vs photo ──► backward (CUDA)
            ▼
     point_cloud.ply ──► export_web.py ──► scene.sfg.gz ──► WebGPU viewer
            │                                                 ▲
            └──► build_semantic.py ──► semantic.bin.gz ───────┘ (text search)
```

| Path | What it is |
|---|---|
| `splatforge/csrc/rasterize.cu` | Tile binning, radix sort, forward and backward rasterization |
| `splatforge/csrc/preprocess.cu` | Fused projection, covariance and SH color, forward and backward |
| `splatforge/render_ref.py` | The plain-PyTorch reference the kernels are tested against |
| `splatforge/densify.py` | Adaptive density control with optimizer-state surgery |
| `splatforge/webformat.py` | The `.sfg` streaming format |
| `splatforge/semantic.py` | SAM + CLIP features, lifting through the backward pass |
| `web/src/shaders/` | WGSL: splat preprocess, radix sort, splat drawing |
| `web/src/story.ts`, `viewer.ts` | The project page and the full-screen viewer |

The full derivation of both backward passes is in [docs/backward.md](docs/backward.md).

## Testing

```bash
pytest          # CUDA tests skip themselves without a GPU
```

- The reference renderer is gradchecked end to end against finite differences in float64.
- The tiled reference matches a brute-force every-pixel-against-every-splat version.
- The CUDA rasterizer and fused kernel match the reference, forward and backward, for SH
  degrees 0 to 3, through early termination, the 1/255 alpha cutoff, frustum clamping, and
  splats behind the camera.
- Lifting a constant feature map returns that constant on every visible splat.
- The WGSL radix sort has an in-browser self-test (`viewer.html?selftest`) for order,
  stability and permutation up to a million keys.

## Run it

Requirements: Linux or WSL2, an NVIDIA GPU, CUDA toolkit 12.x, Python 3.10+, Node 20+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"

# the benchmark scenes, preprocessed by the 3DGS authors (650 MB)
mkdir -p data && cd data
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip tandt_db.zip && cd ..

scripts/reproduce.sh        # train, evaluate and export all four scenes
scripts/after_queue.sh      # make them searchable by text

cd web && npm install --ignore-scripts && npx vite   # the site and viewer
```

## Limits

- Training runs at the resolution the benchmark scenes ship with and keeps at most 2.5
  million splats so it fits in 4 GB.
- The viewer needs WebGPU: current Chrome and Edge, or Safari 26 and later.
- Text search is as good as CLIP's understanding and Segment Anything's masks: objects
  CLIP describes well light up cleanly, rare or very small things may not.

## Credits

Method: Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler and George Drettakis, *3D
Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023. Relevancy
scoring follows LERF (Kerr et al., 2023). Scenes: Tanks and Temples (Knapitsch et al.,
2017) and Deep Blending (Hedman et al., 2018), as preprocessed by the 3DGS authors. CLIP:
Radford et al., 2021. Segment Anything: Kirillov et al., 2023.

MIT licensed.
