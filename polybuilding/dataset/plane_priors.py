"""Version 1 of the Calgary plane prior sidecar format.

The NPZ uses numeric and string arrays readable with allow_pickle=False.
Set scalar version=1 and source to a nonempty string (for example, "planes").
The one-dimensional uids (strings)
and point_sha256 (64-byte ASCII hex) identify the ordered source clouds. Hash
each unaugmented XYZ array in C order as little-endian float32.

For M planes and N points in the split, store normals (M, 3), offsets (M,),
centroids (M, 3), counts (M,), and point_ids (N,). Normals, offsets, and
centroids are floats in the source cloud frame. counts and point_ids are
integers. plane_ptr and point_ptr are integer cumulative offsets per UID,
each starting at zero and ending at M and N respectively.

Each point ID is local to its cloud, with -1 for unassigned points. Sort
planes by descending support count. Each unit-normal plane satisfies
normal @ xyz + offset = 0. Its centroid is the mean of its assigned points.
"""

import hashlib
from pathlib import Path
from typing import NamedTuple

import numpy as np


CALGARY_DATA_DIR = Path("data/calgary")
PLANE_PRIOR_SUBDIR = Path("plane_priors")
FORMAT_VERSION = 1


class PlanePrior(NamedTuple):
    normals: np.ndarray
    offsets: np.ndarray
    centroids: np.ndarray
    counts: np.ndarray
    point_ids: np.ndarray


def source_points(sample):
    if "pts" in sample:
        return np.asarray(sample["pts"], dtype=np.float32)
    return np.asarray(sample["points_normal"], dtype=np.float32)[:, :3]


def source_normals(sample):
    if "pts" in sample:
        return np.asarray(sample["normal"], dtype=np.float32)
    return np.asarray(sample["points_normal"], dtype=np.float32)[:, 3:]


def split_paths(data_dir, split):
    data_dir = Path(data_dir)
    single = data_dir / f"{split}.npz"
    paths = [single] if single.is_file() else sorted(data_dir.glob(f"{split}_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No {split}.npz or {split}_*.npz found in {data_dir}")
    return paths


def load_samples(path):
    with np.load(path, allow_pickle=True) as archive:
        return archive["data"].item() if "data" in archive else archive["npz_list"].tolist()


def point_sha256(points):
    xyz = np.ascontiguousarray(points, dtype="<f4")
    return hashlib.sha256(xyz).hexdigest().encode("ascii")


class PlanePriorArchive:
    def __init__(self, path):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as archive:
            if archive["version"].item() != FORMAT_VERSION:
                raise ValueError(f"{path}: unsupported plane prior format version")
            self.source = archive["source"].item()
            uids = archive["uids"]
            self.digests = archive["point_sha256"]
            self.plane_ptr = archive["plane_ptr"]
            self.point_ptr = archive["point_ptr"]
            self.planes = PlanePrior(*(archive[key] for key in PlanePrior._fields))

        if not isinstance(self.source, str) or not self.source:
            raise ValueError(f"{path}: missing plane prior source")
        self.uid_indices = {uid: idx for idx, uid in enumerate(uids.tolist())}
        size = len(self.uid_indices)
        if size != len(uids) or self.digests.shape != (size,):
            raise ValueError(f"{path}: invalid or duplicate plane prior UIDs")
        n_planes = len(self.planes.counts)
        for ptr, end in ((self.plane_ptr, n_planes),
                         (self.point_ptr, len(self.planes.point_ids))):
            if (ptr.shape != (size + 1,) or ptr.dtype.kind != "i"
                    or ptr[0] != 0 or ptr[-1] != end or np.any(np.diff(ptr) < 0)):
                raise ValueError(f"{path}: invalid plane prior offsets")
        expected_shapes = ((n_planes, 3), (n_planes,), (n_planes, 3), (n_planes,),
                           (self.point_ptr[-1],))
        if any(array.shape != shape for array, shape in zip(self.planes, expected_shapes)):
            raise ValueError(f"{path}: invalid plane prior array shapes")
        if any(array.dtype.kind != "f" for array in self.planes[:3]) or any(
            array.dtype.kind != "i" for array in self.planes[3:]
        ):
            raise ValueError(f"{path}: invalid plane prior array dtypes")

    def for_points(self, uid, points):
        idx = self.uid_indices.get(str(uid))
        if idx is None:
            return None
        start, end = self.plane_ptr[idx:idx + 2]
        first_point, last_point = self.point_ptr[idx:idx + 2]
        prior = PlanePrior(
            *(array[start:end] for array in self.planes[:4]),
            self.planes.point_ids[first_point:last_point],
        )
        if len(points) != len(prior.point_ids) or point_sha256(points) != self.digests[idx]:
            raise ValueError(f"{self.path}: point cloud order or coordinates mismatch for UID {uid}")
        normals, offsets, centroids, counts, ids = prior
        if (not np.isfinite(offsets).all() or not np.isfinite(centroids).all()
                or not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
                or np.any(counts <= 0) or np.any(counts[1:] > counts[:-1])
                or np.any(ids < -1) or np.any(ids >= len(counts))
                or not np.array_equal(np.bincount(ids[ids >= 0], minlength=len(counts)), counts)):
            raise ValueError(f"{self.path}: invalid plane prior parameters or assignments for UID {uid}")
        return prior


def load_plane_prior_archive(data_dir, plane_prior_dir, split):
    directory = Path(plane_prior_dir) if plane_prior_dir else Path(data_dir) / PLANE_PRIOR_SUBDIR
    path = directory / f"{split}.npz"
    try:
        return PlanePriorArchive(path)
    except FileNotFoundError:
        return None


def encode_plane_prior(prior, num_queries, linear, translation, *, num_points):
    """Pack fixed-size queries after xyz' = linear @ xyz + translation."""
    keep = min(len(prior.counts), num_queries) if prior is not None else 0
    geometry = np.zeros((num_queries, 8), dtype=np.float32)
    point_ids = np.full(num_points, -1, dtype=np.int64)
    if keep:
        normals, offsets, centroids, counts, source_ids = prior
        point_ids[:] = np.where(source_ids < keep, source_ids, -1)
        # Inverse transpose transforms plane normals under nonuniform scaling.
        transformed_normals = np.linalg.solve(linear.T, normals[:keep].T).T
        lengths = np.linalg.norm(transformed_normals, axis=1)
        geometry[:keep, :3] = transformed_normals / lengths[:, None]
        geometry[:keep, 3] = (offsets[:keep] - transformed_normals @ translation) / lengths
        geometry[:keep, 4] = counts[:keep] / num_points
        geometry[:keep, 5:] = centroids[:keep] @ linear.T + translation
    return {
        "geometry": geometry,
        "observed": np.arange(num_queries) < keep,
        "point_ids": point_ids,
    }
