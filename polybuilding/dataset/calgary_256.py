"""Calgary 数据集 (chunked + 双格式样本兼容)。"""
from polybuilding.eval_cond_gpt_v2 import evaluate_poly
from polybuilding.dataset.base_ring_dataset import BasePolygonDataset
from polybuilding.dataset.plane_priors import load_plane_prior_archive, source_points


class Dataset(BasePolygonDataset):
    eval_func = staticmethod(evaluate_poly)
    max_vertices_factor = 2
    min_faces = 6

    def __init__(self, args, split_set="train"):
        archive = load_plane_prior_archive(args.data_dir, args.plane_prior_dir, split_set)
        self._plane_prior_archive = archive
        self.has_plane_prior_archive = archive is not None
        super().__init__(args, split_set)
        self._plane_prior_archive = None

    def _convert_sample(self, sample, stats):
        converted = super()._convert_sample(sample, stats)
        if converted is not None and self._plane_prior_archive is not None:
            converted["plane_prior"] = self._plane_prior_archive.for_points(
                sample["uid"], source_points(sample),
            )
        return converted
