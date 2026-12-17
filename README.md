# PolyBuilding

PolyBuilding contains the core PolyAnything model for reconstructing polygonal buildings from oriented point clouds. A plane-aware encoder combines point features with optional plane priors. An autoregressive decoder generates polygon rings directly, including shared vertices. The default training configuration uses the BuildingWorld Calgary split.

## Quick start

Use Python 3.9+, CUDA-enabled PyTorch 2.5.1, and FlashAttention 2. Training was tested with the CUDA 12.1 build of PyTorch. Install the remaining dependencies with `pip install -r requirements.txt`.

Place the externally prepared, disjoint Calgary splits in `data/calgary/` as `train.npz` and `test.npz` (or as `train_*.npz` and `test_*.npz` chunks). The supported formats are `data` records with `uid`, `vert`, `face` (zero-based), `pts`, and `normal`, or `npz_list` records with `uid`, `vertices`, `order` (one-based), and `points_normal`. Training batches require the same point count per building.

```bash
python train.py --shapevae_checkpoint /path/to/shapevae-256.ckpt
python predict.py --weights /path/to/checkpoint_final.pth
```

To use precomputed plane priors, place them in `data/calgary/plane_priors/{train,test}.npz` using the [plane prior format](polybuilding/dataset/plane_priors.py). Training and prediction use point-only queries when a prior file is absent or a building has no prior entry. Supplied entries must match the original point order and coordinates. Use `--data_dir` and `--plane_prior_dir` to point to other locations.

Initialize fresh training with the [Michelangelo](https://github.com/NeuralCarver/Michelangelo) ShapeVAE checkpoint. Prediction uses a PolyAnything checkpoint with plane-prior queries, reads the Calgary test split by default, and writes polygon OBJ files in the input NPZ coordinate frame. Supply the data and checkpoints separately.

## ToDo

- [ ] Release the PolyPRM code and model weights.
