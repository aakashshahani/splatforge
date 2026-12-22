# splatforge

Gaussian splatting implemented from scratch: my own CUDA kernels for training, my own
compressed format, and a WebGPU renderer that draws the result live in the browser. All
of it trains on my laptop's GTX 1650, which has 4 GB of memory, and you can search the
scenes with words.

**Live site: [splatforge3d.vercel.app](https://splatforge3d.vercel.app)** (needs WebGPU,
so current Chrome or Edge, or Safari 26+)

![Flying through the Truck scene in the browser viewer](assets/flythrough.webp)

<sub>That's the WebGPU viewer rendering the trained scene, not the original video.</sub>

## The short version, no background needed

You walk around something taking a couple of hundred ordinary photos. This project turns
those photos into a 3D scene you can fly through in your browser, from angles nobody
actually photographed, and it still looks like a photo.

It doesn't build the scene out of triangles the way a video game does. Think of a
pointillist painting, except in 3D: the scene is about two million tiny, soft, see-through
dots of color floating in space. Look at them from any direction and they blend into a
picture.

Nobody places those dots by hand. A program starts with a rough guess and then, tens of
thousands of times, renders the dots from the exact spot where one of the photos was
taken, compares that with the real photo, and moves, reshapes and recolors every dot a
tiny bit to make them match better. Dots get split where there isn't enough detail and
deleted where they aren't helping. After a couple of hours, the dots look right from
every angle, including ones the program never had a photo of.

On top of that, every dot also remembers *what* it is. Type "wheel" and the dots that make
up the wheels light up, in 3D.

**How do I know it works?** Some of the photos are kept hidden during training. At the end,
the program renders those exact viewpoints and the renders get compared with the real
photos. The table further down uses the same three scores as the original research paper,
so the numbers line up directly:

- **PSNR** measures how close the pixels are (higher is better; around 25 is a close
  match, where the differences mostly show up as slight softness)
- **SSIM** measures whether the structure and textures match (1.0 would be identical)
- **LPIPS** is a "does this look different to a person" score (lower is better)

**What makes it hard?** Doing all of that fast enough to be practical means writing code
that runs directly on the graphics card, thousands of tiny calculations in parallel. Most
people use the original authors' code or a library for that part. I wrote it
myself, except the sort inside the CUDA rasterizer (NVIDIA's CUB library), and made it fit on a laptop graphics card with 4 GB of memory when the research
used one with 48 GB.

## Why I built this

I wanted to actually understand 3D Gaussian Splatting
([Kerbl et al., SIGGRAPH 2023](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/))
instead of running someone else's code, so I set myself a rule: no reference
implementation and no splatting library. Every layer that is specific to splatting gets written by hand, from
the gradient math up to the pixels on screen.

The idea is simple. A scene is millions of small, soft, semi-transparent colored blobs.
Training renders them from the exact spot each photo was taken, compares the render with
the photo, and nudges every blob (position, shape, color, transparency) to close the gap,
splitting blobs where detail is missing and deleting the ones that do nothing. After
30,000 rounds of that, any new viewpoint looks like a photo too.

## What's in here

- A differentiable rasterizer in CUDA: tile binning, a GPU radix sort (NVIDIA's CUB), front-to-back
  blending, and a backward pass I derived by hand. It rebuilds transparency by division on
  the way back, so it never has to store per-pixel lists.
- A fused kernel that projects every splat, works out its 2D shape and evaluates its
  view-dependent color in one go, with its own analytic backward pass.
- Densification (clone, split, prune) that carries the Adam state along through every
  change.
- A plain PyTorch renderer that all the CUDA is tested against. The rasterizer agrees with
  it to under 1e-6 going forward and about 1e-6 on every gradient (relative to the largest
  one); the fused projection kernel to about 1e-5. The tests hold both to ten times that.
- A streaming format for the web, about 13× smaller than the trained PLY.
- A WebGPU viewer with its own radix sort written in WGSL.
- Text search: every splat carries a CLIP embedding, carried onto the splats through the
  rasterizer's own backward pass (more on that below).

## Results

Scored the same way as the paper: hold out every 8th photo, train on the rest for 30,000
steps, then compare renders against the held-out photos. Paper numbers are the authors'
per-scene results from Tables 7, 8 and 9 of
[arXiv:2308.04079](https://arxiv.org/abs/2308.04079), which they trained on an A6000.

<!-- results:start -->
| Scene | PSNR ↑ | SSIM ↑ | LPIPS ↓ (paper's way) | Paper PSNR | Paper SSIM | Paper LPIPS | LPIPS, [-1, 1] inputs | Training | Splats | Download |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Truck <sub>Tanks and Temples</sub> | **25.46** | **0.886** | **0.144** | 25.19 | 0.879 | 0.148 | 0.176 | 121 min | 2.00M | 35.3 MB |
| Train <sub>Tanks and Temples</sub> | **21.99** | **0.821** | **0.200** | 21.10 | 0.802 | 0.218 | 0.242 | 94 min | 1.09M | 18.4 MB |
| Playroom <sub>Deep Blending</sub> | **30.25** | **0.910** | 0.240 | 30.04 | 0.906 | 0.241 | 0.313 | 137 min | 1.88M | 33.3 MB |
| Dr Johnson <sub>Deep Blending</sub> | **29.31** | **0.905** | 0.243 | 28.77 | 0.899 | 0.244 | 0.320 | 145 min | 1.80M | 32.7 MB |
<!-- results:end -->

PSNR and SSIM come out above the paper on all four scenes. LPIPS is better on Truck and
Train and level on Playroom and Dr Johnson (within 0.001), on a GPU with a twelfth of the
memory. Each scene is one training run (seed 0), so differences of a few tenths of a dB
or a few thousandths of LPIPS are within what a different seed could change.

LPIPS is computed the way the authors' code does it: renders saved at 8 bits, images fed in
as [0, 1]. The lpips package documents [-1, 1] inputs, which gives higher numbers for the
same renders, so that column is there too but is not comparable with the paper. Splats is
the trained count; the web file drops splats under 1/255 opacity, which is why it is a
little smaller. The step-7,000 pruning change described below was picked by looking at
Truck's test PSNR.

![A held-out photo next to the render from the same camera](assets/compare.jpg)

<sub>Left is a photo the model never saw during training. Right is my render from the same camera.</sub>

## Watch it learn

![Training timelapse: the scene condensing out of a sparse point cloud](assets/timelapse.webp)

## Search the scene with words

![Searching the Truck scene](assets/search.webp)

Segment Anything finds the objects in each training photo and CLIP describes each one
(with the background greyed out), mixed with CLIP's view of a few larger crops for
context. That gives every photo a map of what's where. The next step is getting those 2D
maps onto the 3D splats without training anything. For a fixed camera, the rasterizer's
backward pass already computes

$$\frac{\partial}{\partial c_i} \sum_p g_p \cdot C_p = \sum_p w_{ip}\, g_p$$

where $w_{ip}$ is how much splat $i$ contributes to pixel $p$. If you feed a feature map
in as $g$ (and a map of ones to normalize), every splat comes back with the weighted
average of the features it covers. So the same code that trains the scene also labels it.
A k-means codebook then squeezes each splat's meaning into a 2-byte code. In the browser,
your query goes through CLIP's text side (downloaded only if you type something that isn't
a suggestion) and gets scored against the codebook; matching splats glow and everything
else fades back.

I've only checked search by eye so far. There's no labelled benchmark behind it, and the
match threshold is a fixed constant rather than something tuned on data.

## Things that went wrong along the way

**A pruning rule that silently does nothing.** The paper's code tracks each splat's
biggest on-screen size so it can prune ones that blow up. But the tracker gets reset
inside densification, right before pruning reads it, so the rule never actually fires. I
had implemented it the way it's described, and it was deleting big, legitimate splats
like the ground right in front of the camera. On Truck at step 7,000 that was the
difference between **21.57 dB** with the rule and **23.85 dB** without it (the paper
reports 23.51). It's off by default now (`DensifyConfig.prune_screen`).

**Running out of memory at 1.8 million splats.** Densification used to rebuild every
parameter and its optimizer state on the GPU, so for a moment it held two copies of
everything, which a 4 GB card doesn't have to spare, and the first full Truck run crashed
less than an hour in. Now each tensor goes through host memory one at a time. Measured with
`scripts/densify_memory.py` (synthetic splats, 10% of them cloned or split in one step), the
spike above where memory ends up after the step went from 0.74 GB to 0.08 GB at 1.5 million
splats; at 2 million the old code ran this card out of memory, and the new one spikes
0.11 GB. Both make the same clone, split and prune decisions.

**fp16 being slower.** I assumed half precision would speed up CLIP. On this card it's
about 3× slower (GTX 16-series cards have no tensor cores), so everything stays fp32.

**Two models that don't fit together.** Segment Anything and CLIP on the GPU at once
pushed past 4 GB, and Windows started paging GPU memory, which slowed everything to a crawl.
The search build now runs in two passes, segmentation first and then CLIP, with one model
loaded at a time.

## Performance

One full training step (render, loss, backward, Adam) on a trained Truck scene. This was
measured on an earlier Truck run with 1.78 million splats (`outputs/archive/truck_v1`); on
the final 2.0 million splat model the slowest version runs out of memory on 4 GB.

<!-- perf:start -->
| Version | ms / step | Speedup |
|---|---:|---:|
| CUDA rasterizer, PyTorch autograd for projection and color | 1156 | 1.0× |
| Fused projection, shape and color kernel | 206 | 5.6× |
| Warp-level gradient reduction | 172 | 6.7× |

<sub>One full training step (render, loss, backward, optimizer) on 1.78 million splats at 979×546, averaged over 40 steps on an NVIDIA GeForce GTX 1650.</sub>
<!-- perf:end -->

My first version had the CUDA rasterizer but did projection and color with ordinary
PyTorch operations, which meant hundreds of tiny kernel launches every step. Fusing all of
that into one kernel per splat (and deriving its backward pass by hand) was the big win.
The last bit came from the backward rasterizer: all 32 threads in a warp work on the same
splat at the same time, so summing their gradients with warp shuffles before writing beats
32 threads fighting over the same atomic add.

## How it fits together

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

| Where | What |
|---|---|
| `splatforge/csrc/rasterize.cu` | Tile binning, sorting (through CUB), forward and backward rasterization |
| `splatforge/csrc/preprocess.cu` | Projection, 2D shape and SH color, forward and backward |
| `splatforge/render_ref.py` | The slow PyTorch renderer everything is checked against |
| `splatforge/densify.py` | Clone, split and prune, with the optimizer state kept in sync |
| `splatforge/webformat.py` | The `.sfg` streaming format |
| `splatforge/semantic.py` | SAM + CLIP features and the backward-pass lifting |
| `web/src/shaders/` | WGSL for the splat preprocess, radix sort and drawing |
| `web/src/story.ts`, `viewer.ts` | The project page and the full-screen viewer |

I wrote up the math for both backward passes in [docs/backward.md](docs/backward.md).

## Tests

```bash
pytest          # the CUDA tests skip themselves if there's no GPU (so they skip in CI)
cd web && npm test    # the viewer's scene loader and camera, Node 22.7+
```

- The PyTorch reference is gradchecked end to end against finite differences in float64.
- The tiled reference matches a brute-force version that checks every pixel against every
  splat.
- The CUDA kernels match the reference forward and backward for SH degrees 0 to 3,
  including early termination, the 1/255 alpha cutoff, frustum clamping and splats behind
  the camera. The SH color gradients are also checked one basis at a time.
- The train/test split is checked against the paper's protocol (every 8th photo by name),
  and SSIM and PSNR against known values and an independent NumPy SSIM.
- Lifting a constant feature map gives back that constant on every visible splat.
- The viewer's loader reads a small scene file number for number as Python does, whole or in
  7-byte pieces, and refuses cut-off files and format versions it doesn't know. The camera math
  is tested too; drawing on the GPU is not covered by an automated test.
- The WGSL radix sort has a self-test in the browser (`viewer.html?selftest`) that checks
  order, stability and that nothing gets lost, up to a million keys.

## Running it

You'll need Linux or WSL2, an NVIDIA GPU, the CUDA 12 toolkit, Python 3.10+ and Node 20+.
The CUDA kernels compile the first time they're used (a minute or two, cached after that),
which needs `ninja` and an `nvcc` whose major version matches the CUDA build of torch, so
pick the torch wheel that matches your toolkit. I used torch 2.6 with CUDA 12.4.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install ninja
pip install -e ".[dev,eval,semantic]"   # eval adds LPIPS, semantic adds CLIP and SAM

# the four benchmark scenes, already preprocessed by the 3DGS authors (650 MB)
mkdir -p data && cd data
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip tandt_db.zip && cd ..

scripts/reproduce.sh        # train, evaluate and export all four scenes
scripts/after_queue.sh      # then make them searchable (waits if reproduce.sh is still running)

cd web && npm ci --ignore-scripts && npx vite   # the site and viewer
```

The site's scenes and story data (`web/public/scenes`, `web/public/story`) are generated,
not checked in, so a fresh clone shows an empty site until `reproduce.sh` has run. It
writes them with `scripts/export_web.py` for each scene and `scripts/export_site.py` at the
end; to redo just that step for runs you already have:

```bash
python scripts/export_web.py outputs/truck --id truck --title Truck
python scripts/export_site.py --hero truck --runs truck train playroom drjohnson
```

## Limits

- Training uses the resolution the benchmark scenes come in and caps the scene at 2.5
  million splats so it fits in 4 GB. Dr Johnson still ran out at 2.5 million, so it was
  trained with a 1.8 million cap; `scripts/reproduce.sh` uses the same caps.
- The viewer needs WebGPU (current Chrome and Edge, or Safari 26 and later).
- Search is only as good as CLIP and Segment Anything. Things CLIP knows well light up
  cleanly; very small or unusual things sometimes don't.

## Credits

The method is from Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler and George
Drettakis, *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (SIGGRAPH 2023).
The relevancy scoring follows LERF (Kerr et al., 2023). The scenes are Tanks and Temples
(Knapitsch et al., 2017) and Deep Blending (Hedman et al., 2018), as preprocessed by the
3DGS authors. CLIP is from Radford et al. (2021) and Segment Anything from Kirillov et al.
(2023).

MIT licensed.
