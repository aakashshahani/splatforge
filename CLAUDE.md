# splatforge: notes for AI coding agents

3D Gaussian Splatting written from scratch: a PyTorch reference renderer, hand-written CUDA forward and backward kernels (`splatforge/csrc/`), training with densification, a web streaming format and a WebGPU viewer (`web/`). Read `README.md` before changing any number in it.

## Rules the code and tests enforce (do not weaken them)

- **No reference implementation and no splatting library.** That is the point of the project. Do not add gsplat, diff-gaussian-rasterization or similar as a dependency, and do not copy their kernels.
- **The PyTorch reference is the oracle.** It is gradchecked against finite differences in float64, and every CUDA kernel must match it forward and backward (SH degrees 0 to 3, early termination, the 1/255 alpha cutoff, frustum clamping, splats behind the camera) within the tolerances in `tests/test_cuda.py`. Never loosen a tolerance to make a kernel pass.
- **Densification carries optimizer state.** Clone, split and prune must move the Adam moments with the splats (`tests/test_densify.py`).
- **Evaluation follows the paper's protocol.** Every 8th image by name is held out; PSNR, SSIM and LPIPS are computed the paper's way. Changing the split or the metric code changes every number in the README.
- **README results are generated.** The table between `<!-- results:start -->` and `<!-- results:end -->` comes from `scripts/update_readme.py`; never edit it by hand.
- **CUDA tests skip without a GPU,** so CI does not run them. Any kernel change must be tested locally on the GPU before it is committed.

## Commands

```bash
pytest -q             # CPU tests everywhere; CUDA tests only with a GPU
ruff check .
cd web && npm ci && npm run build
```

The kernels compile on first use and need an `nvcc` whose major version matches torch's CUDA build (see README "Running it"). Training a scene takes 1.5 to 2.5 hours on a 4 GB laptop GPU: never start one without being asked.
