"""
polybuilding.utils

公共工具集合，按职责分为三个子模块：

  - polygon_utils: 多边形 / 环几何工具与 OBJ I/O
  - token_vocab:   token 词汇表与序列编解码
  - samplers:      PyTorch DataLoader 采样器

为了向后兼容旧的扁平 import 路径，本 __init__ 重新导出最常用的符号，
允许 `from polybuilding.utils import TokenVocabV4` 这种形式。
"""

from .polygon_utils import (
    rings_to_lines,
    SaveWireframe,
    SavePolyModel,
    SaveRingLines,
    SavePointCloud,
    fix_face_normals_outward,
    clean_polygon_mesh,
    close_bottom_faces,
    estimate_normals_pca,
    farthest_point_sample_np,
    fix_sampling,
)

from .token_vocab import (
    TokenVocabV4,
    tokenize_rings_v4,
    detokenize_rings_v4,
    tokenize,
    tokenize_rings,
    detokenize,
    detoken_ring,
    seq_readable,
)

from .samplers import (
    ProgressivelyBalancedSampler,
)

__all__ = [
    # polygon_utils
    "rings_to_lines",
    "SaveWireframe",
    "SavePolyModel",
    "SaveRingLines",
    "SavePointCloud",
    "fix_face_normals_outward",
    "clean_polygon_mesh",
    "close_bottom_faces",
    "estimate_normals_pca",
    "farthest_point_sample_np",
    "fix_sampling",
    # token_vocab
    "TokenVocabV4",
    "tokenize_rings_v4",
    "detokenize_rings_v4",
    "tokenize",
    "tokenize_rings",
    "detokenize",
    "detoken_ring",
    "seq_readable",
    # samplers
    "ProgressivelyBalancedSampler",
]
