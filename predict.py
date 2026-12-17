"""Reconstruct polygonal meshes from Calgary point clouds with optional plane priors."""

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from polybuilding.dataset.plane_priors import (
    CALGARY_DATA_DIR, encode_plane_prior, load_plane_prior_archive, load_samples,
    source_normals, source_points, split_paths,
)
from polybuilding.eval_cond_gpt_v2 import dedupe_vertices
from polybuilding.models.single_gpt_ring_v2_PAE import SingleGPT_PAE
from polybuilding.utils import SavePolyModel, fix_face_normals_outward
from options import add_model_args


def prepare_sample(sample, archive, num_queries):
    uid = str(sample["uid"])
    points, normals = source_points(sample), source_normals(sample)
    prior = archive.for_points(uid, points) if archive is not None else None

    # Reproduce Calgary validation normalization for labeled samples.
    vertices = sample.get("vert", sample.get("vertices"))
    geometry = points if vertices is None else np.concatenate(
        [np.asarray(vertices, dtype=np.float32), points], axis=0,
    )
    center = (geometry.min(axis=0) + geometry.max(axis=0)) / 2
    centered = geometry - center
    lower, upper = centered.min(axis=0), centered.max(axis=0)
    correction, span = (lower + upper) / 2, (upper - lower).max()
    if not np.isfinite(span) or span <= 0:
        raise ValueError(f"{uid}: point cloud has invalid extent")
    xyz = ((points - center - correction) / span).clip(-0.5, 0.5)
    surface = np.concatenate([xyz, normals], axis=-1).astype(np.float32)
    encoded = encode_plane_prior(
        prior, num_queries, np.eye(3) / span, (-center - correction) / span, num_points=len(points),
    )
    return uid, surface, encoded, center.astype(np.float64) + correction, span


@torch.inference_mode()
def predict(args, model, archive, paths):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    total = saved = 0
    seen = set()
    for path in paths:
        samples = load_samples(path)
        for start in tqdm(range(0, len(samples), args.batchsize), desc=path.name):
            rows = [prepare_sample(sample, archive, args.num_plane_queries)
                    for sample in samples[start:start + args.batchsize]]
            uids, surfaces, priors, centers, spans = zip(*rows)
            for uid in uids:
                if not uid or uid in seen or Path(uid).name != uid:
                    raise ValueError(f"Invalid or duplicate sample UID {uid!r}")
                seen.add(uid)
            condition = {
                "pc_normal": torch.from_numpy(np.stack(surfaces)).cuda(),
                "plane_prior": {
                    key: torch.from_numpy(np.stack([prior[key] for prior in priors])).cuda()
                    for key in priors[0]
                },
            }
            with torch.autocast("cuda", dtype=torch.bfloat16):
                meshes, _ = model(condition, is_eval=True, normalize=False)

            for uid, center, span, (vertices, rings) in zip(uids, centers, spans, meshes):
                total += 1
                if rings:
                    rings = fix_face_normals_outward(vertices, rings)
                    vertices, rings = dedupe_vertices(vertices, rings, eps=0.5)
                if not rings:
                    tqdm.write(f"{uid}: no valid polygon faces generated")
                    continue
                vertices = (vertices / args.n_discrete_size - 0.5) * span + center
                SavePolyModel(vertices, [[int(i) + 1 for i in ring] for ring in rings],
                              args.output_dir / f"pred_{uid}.obj")
                saved += 1
    print(f"Saved {saved}/{total} polygon meshes to {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=CALGARY_DATA_DIR)
    parser.add_argument("--plane_prior_dir", type=Path, help="Plane priors (default DATA_DIR/plane_priors)")
    parser.add_argument("--weights", type=Path, required=True, help="PolyAnything checkpoint with prior queries")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--output_dir", type=Path, default=Path("predictions"))
    parser.add_argument("--batchsize", type=int, default=1)
    add_model_args(parser)
    args = parser.parse_args()
    if args.batchsize < 1:
        parser.error("--batchsize must be positive")
    paths = split_paths(args.data_dir, args.split)
    archive = load_plane_prior_archive(args.data_dir, args.plane_prior_dir, args.split)
    if not torch.cuda.is_available():
        parser.error("prediction requires a CUDA GPU with FlashAttention 2 support")

    model = SingleGPT_PAE(args)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model = model.float().cuda()
    model.eval()
    predict(args, model, archive, paths)


if __name__ == "__main__":
    main()
