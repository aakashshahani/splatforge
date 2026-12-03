# splatforge

3D Gaussian Splatting written from scratch: a PyTorch reference renderer, hand-written
CUDA kernels for the forward and backward pass, and a WebGPU viewer.

Work in progress.

## Layout

- `splatforge/colmap.py`: COLMAP sparse model reader (binary and text)
- `splatforge/scene.py`: cameras, image loading, train/test split
- `splatforge/render_ref.py`: reference rasterizer in plain PyTorch, the spec the CUDA kernels must match
- `scripts/train.py`: training loop

## Data

Scenes go in `data/`. The benchmark scenes used here (Tanks and Temples, Deep Blending)
come preprocessed from the original 3DGS authors:

```bash
mkdir -p data && cd data
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip tandt_db.zip
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```
