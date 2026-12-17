"""
PolyAnything Evaluation Metrics
===============================
Building polygon / wireframe evaluation: Corner/Edge P/R/F1, ACO, WED, Chamfer/Hausdorff Distance.

两种输入形态：
    多边形 (evaluate_polygon):
        pred_faces: List[List[int]] - 每个面是一个顶点索引列表
    线框 (evaluate_wireframe):
        pred_lines: array-like (E, 2) - 每条边是 (v1, v2) 索引对

Usage:
    from polyanything_metrics import evaluate_polygon, evaluate_wireframe
    poly_results = evaluate_polygon(pred_v, pred_faces, gt_v, gt_faces)
    wire_results = evaluate_wireframe(pred_v, pred_lines, gt_v, gt_lines)

References:
    - BWFormer (CVPR 2025): Corner/Edge metrics, ACO, WED
    - Building3D dataset evaluation protocol
    - PC2WF (ICLR 2021): Wireframe Edit Distance
"""

import numpy as np
from scipy.spatial import KDTree
from scipy.optimize import linear_sum_assignment
from typing import List, Tuple, Dict, Optional, Set
import mapbox_earcut as _earcut

# =============================================================================
# 1. Corner (Vertex) Metrics: Precision, Recall, F1, ACO
# =============================================================================

def match_corners(pred_corners: np.ndarray,
                  gt_corners: np.ndarray,
                  threshold: float = 0.1
                  ) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """
    Bipartite matching between predicted and GT corners using Hungarian algorithm.

    Args:
        pred_corners: (M, 3) predicted corner coordinates
        gt_corners:   (N, 3) ground truth corner coordinates
        threshold:    maximum L2 distance to count as a valid match

    Returns:
        matches:   list of (pred_idx, gt_idx) pairs within threshold
        cost_matrix: (M, N) pairwise L2 distance matrix
    """
    if len(pred_corners) == 0 or len(gt_corners) == 0:
        return [], np.array([])

    # Pairwise L2 distance matrix
    diff = pred_corners[:, None, :] - gt_corners[None, :, :]  # (M, N, 3)
    cost_matrix = np.linalg.norm(diff, axis=2)                # (M, N)

    # Hungarian algorithm for optimal assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # Filter by threshold
    matches = []
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= threshold:
            matches.append((r, c))

    return matches, cost_matrix


def corner_precision_recall_f1(pred_corners: np.ndarray,
                                gt_corners: np.ndarray,
                                threshold: float = 0.1
                                ) -> Dict[str, float]:
    """
    Compute Corner Precision, Recall, and F1.

    A predicted corner is a True Positive if it matches a GT corner
    within the distance threshold (using Hungarian matching).

    Args:
        pred_corners: (M, 3) predicted
        gt_corners:   (N, 3) ground truth
        threshold:    L2 distance threshold for a valid match

    Returns:
        dict with keys: corner_precision, corner_recall, corner_f1
    """
    if len(pred_corners) == 0 and len(gt_corners) == 0:
        return {"corner_precision": 1.0, "corner_recall": 1.0, "corner_f1": 1.0}
    if len(pred_corners) == 0:
        return {"corner_precision": 0.0, "corner_recall": 0.0, "corner_f1": 0.0}
    if len(gt_corners) == 0:
        return {"corner_precision": 0.0, "corner_recall": 0.0, "corner_f1": 0.0}

    matches, _ = match_corners(pred_corners, gt_corners, threshold)
    tp = len(matches)

    precision = tp / len(pred_corners) if len(pred_corners) > 0 else 0.0
    recall = tp / len(gt_corners) if len(gt_corners) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "corner_precision": precision,
        "corner_recall": recall,
        "corner_f1": f1,
    }


def average_corner_offset(pred_corners: np.ndarray,
                          gt_corners: np.ndarray,
                          threshold: float = 0.1
                          ) -> float:
    """
    Average Corner Offset (ACO): mean L2 distance between matched corners.

    Only considers corners that are successfully matched (within threshold).
    If no corners are matched, returns the threshold as a penalty.

    Args:
        pred_corners: (M, 3) predicted
        gt_corners:   (N, 3) ground truth
        threshold:    matching threshold

    Returns:
        ACO value (lower is better)
    """
    if len(pred_corners) == 0 or len(gt_corners) == 0:
        return threshold  # penalty for empty prediction/GT

    matches, cost_matrix = match_corners(pred_corners, gt_corners, threshold)

    if len(matches) == 0:
        return threshold

    offsets = [cost_matrix[r, c] for r, c in matches]
    return float(np.mean(offsets))


# =============================================================================
# 2. Edge Metrics: Precision, Recall, F1
# =============================================================================

def _extract_edges_from_faces(faces: List[List[int]]) -> Set[Tuple[int, int]]:
    """Extract unique undirected edges from face definitions."""
    edges = set()
    for face in faces:
        n = len(face)
        for i in range(n):
            v1, v2 = face[i], face[(i + 1) % n]
            edge = (min(v1, v2), max(v1, v2))
            edges.add(edge)
    return edges


def _extract_edges_from_lines(lines) -> Set[Tuple[int, int]]:
    """把 (E, 2) 线段索引数组转成去重无向边集 (v1<v2)。"""
    arr = np.asarray(lines).reshape(-1, 2)
    edges = set()
    for v1, v2 in arr:
        v1, v2 = int(v1), int(v2)
        if v1 == v2:
            continue
        edges.add((min(v1, v2), max(v1, v2)))
    return edges


def _edge_to_coordinates(edges: Set[Tuple[int, int]],
                         vertices: np.ndarray
                         ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Convert edge index pairs to coordinate pairs."""
    coord_edges = []
    for v1, v2 in edges:
        if v1 < len(vertices) and v2 < len(vertices):
            coord_edges.append((vertices[v1], vertices[v2]))
    return coord_edges


def _edge_distance(edge_a: Tuple[np.ndarray, np.ndarray],
                   edge_b: Tuple[np.ndarray, np.ndarray]) -> float:
    """
    Distance between two edges, defined as the minimum of:
      - mean(||a1-b1|| + ||a2-b2||) / 2
      - mean(||a1-b2|| + ||a2-b1||) / 2
    This accounts for edge direction ambiguity.
    """
    a1, a2 = edge_a
    b1, b2 = edge_b
    d_forward = (np.linalg.norm(a1 - b1) + np.linalg.norm(a2 - b2)) / 2.0
    d_reverse = (np.linalg.norm(a1 - b2) + np.linalg.norm(a2 - b1)) / 2.0
    return min(d_forward, d_reverse)


def _edge_prf1_from_sets(pred_edge_set: Set[Tuple[int, int]],
                         gt_edge_set: Set[Tuple[int, int]],
                         pred_vertices: np.ndarray,
                         gt_vertices: np.ndarray,
                         threshold: float) -> Dict[str, float]:
    """共享 edge P/R/F1 主体逻辑 (Hungarian 匹配 edge 坐标对)。"""
    pred_edges = _edge_to_coordinates(pred_edge_set, pred_vertices)
    gt_edges = _edge_to_coordinates(gt_edge_set, gt_vertices)

    if len(pred_edges) == 0 and len(gt_edges) == 0:
        return {"edge_precision": 1.0, "edge_recall": 1.0, "edge_f1": 1.0}
    if len(pred_edges) == 0 or len(gt_edges) == 0:
        return {"edge_precision": 0.0, "edge_recall": 0.0, "edge_f1": 0.0}

    n_pred = len(pred_edges)
    n_gt = len(gt_edges)
    cost_matrix = np.zeros((n_pred, n_gt))
    for i in range(n_pred):
        for j in range(n_gt):
            cost_matrix[i, j] = _edge_distance(pred_edges[i], gt_edges[j])

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    tp = sum(1 for r, c in zip(row_ind, col_ind) if cost_matrix[r, c] <= threshold)

    precision = tp / n_pred if n_pred > 0 else 0.0
    recall = tp / n_gt if n_gt > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
    }


def edge_precision_recall_f1(pred_vertices: np.ndarray,
                              pred_faces: List[List[int]],
                              gt_vertices: np.ndarray,
                              gt_faces: List[List[int]],
                              threshold: float = 0.1
                              ) -> Dict[str, float]:
    """Edge P/R/F1 (输入为多边形面)。"""
    return _edge_prf1_from_sets(
        _extract_edges_from_faces(pred_faces),
        _extract_edges_from_faces(gt_faces),
        pred_vertices, gt_vertices, threshold,
    )


def edge_precision_recall_f1_lines(pred_vertices: np.ndarray,
                                    pred_lines,
                                    gt_vertices: np.ndarray,
                                    gt_lines,
                                    threshold: float = 0.1
                                    ) -> Dict[str, float]:
    """Edge P/R/F1 (输入为线段 (E, 2))。"""
    return _edge_prf1_from_sets(
        _extract_edges_from_lines(pred_lines),
        _extract_edges_from_lines(gt_lines),
        pred_vertices, gt_vertices, threshold,
    )


# =============================================================================
# 3. Wireframe Edit Distance (WED)
# =============================================================================

def _wed_from_edge_sets(pred_vertices: np.ndarray,
                        gt_vertices: np.ndarray,
                        pred_edge_set: Set[Tuple[int, int]],
                        gt_edge_set: Set[Tuple[int, int]],
                        corner_thresh: float) -> float:
    """WED 共享实现，由 face / line 入口提供对应的 edge 集合。"""
    matches, cost_matrix = match_corners(pred_vertices, gt_vertices, corner_thresh)

    matched_pred = set(r for r, c in matches)
    matched_gt = set(c for r, c in matches)

    corner_sub_cost = sum(
        min(cost_matrix[r, c] / corner_thresh, 1.0) for r, c in matches
    )
    corner_del_cost = len(pred_vertices) - len(matched_pred)
    corner_ins_cost = len(gt_vertices) - len(matched_gt)
    total_corner_cost = corner_sub_cost + corner_del_cost + corner_ins_cost

    pred_to_gt = {r: c for r, c in matches}
    mapped_pred_edges = set()
    for v1, v2 in pred_edge_set:
        if v1 in pred_to_gt and v2 in pred_to_gt:
            g1, g2 = pred_to_gt[v1], pred_to_gt[v2]
            mapped_pred_edges.add((min(g1, g2), max(g1, g2)))

    edge_tp = mapped_pred_edges & gt_edge_set
    edge_del_cost = len(pred_edge_set) - len(edge_tp)
    edge_ins_cost = len(gt_edge_set) - len(edge_tp)
    total_edge_cost = edge_del_cost + edge_ins_cost

    total_gt_elements = len(gt_vertices) + len(gt_edge_set)
    if total_gt_elements == 0:
        return 0.0
    return float((total_corner_cost + total_edge_cost) / total_gt_elements)


def wireframe_edit_distance(pred_vertices: np.ndarray,
                            pred_faces: List[List[int]],
                            gt_vertices: np.ndarray,
                            gt_faces: List[List[int]],
                            corner_thresh: float = 0.1
                            ) -> float:
    """
    Wireframe Edit Distance (WED) - 输入为多边形面。

    Measures the cost of transforming the predicted wireframe into the GT
    wireframe via elementary edit operations:
      - Corner insertion (unmatched GT corner): cost = 1
      - Corner deletion (unmatched pred corner): cost = 1
      - Corner substitution (matched but offset): cost = offset / corner_thresh (capped at 1)
      - Edge insertion (unmatched GT edge): cost = 1
      - Edge deletion (unmatched pred edge): cost = 1

    WED is normalized by the total number of GT corners + GT edges.
    Lower is better (0 = perfect reconstruction).
    """
    return _wed_from_edge_sets(
        pred_vertices, gt_vertices,
        _extract_edges_from_faces(pred_faces),
        _extract_edges_from_faces(gt_faces),
        corner_thresh,
    )


def wireframe_edit_distance_lines(pred_vertices: np.ndarray,
                                   pred_lines,
                                   gt_vertices: np.ndarray,
                                   gt_lines,
                                   corner_thresh: float = 0.1
                                   ) -> float:
    """WED (输入为线段 (E, 2))。计算逻辑与面版本一致。"""
    return _wed_from_edge_sets(
        pred_vertices, gt_vertices,
        _extract_edges_from_lines(pred_lines),
        _extract_edges_from_lines(gt_lines),
        corner_thresh,
    )


# =============================================================================
# 4. Surface Distance Metrics: Chamfer Distance & Hausdorff Distance
# =============================================================================

def _sample_points_on_mesh(vertices: np.ndarray,
                           faces: List[List[int]],
                           num_samples: int = 10000, *, rng=None,
                           require_surface: bool = False,
                           ) -> np.ndarray:
    """
    Uniformly sample points on the mesh surface.

    For each polygon face, the face normal is computed via Newell's method,
    the polygon is projected onto its 2D supporting plane and triangulated
    with earcut (which handles non-convex polygons), then triangles are
    globally sampled proportional to area with vectorized barycentric
    coordinates. Adapted from ``bayern_process.sample_point_by_planes``.

    Args:
        vertices: (V, 3) vertex coordinates
        faces: list of polygon vertex index lists
        num_samples: total number of points to sample

    Returns:
        points: (num_samples, 3) sampled surface points
    """
    rng = np.random if rng is None else rng
    v0_list: List[np.ndarray] = []
    v1_list: List[np.ndarray] = []
    v2_list: List[np.ndarray] = []
    area_list: List[float] = []

    for face in faces:
        if len(face) < 3:
            continue

        face_verts = vertices[face].astype(np.float64)  # (k, 3)
        k = len(face_verts)

        # --- Newell's method face normal (robust for non-planar polygons) ---
        nxt = np.roll(face_verts, -1, axis=0)
        face_normal = np.array([
            np.sum((face_verts[:, 1] - nxt[:, 1]) * (face_verts[:, 2] + nxt[:, 2])),
            np.sum((face_verts[:, 2] - nxt[:, 2]) * (face_verts[:, 0] + nxt[:, 0])),
            np.sum((face_verts[:, 0] - nxt[:, 0]) * (face_verts[:, 1] + nxt[:, 1])),
        ], dtype=np.float64)

        norm_len = np.linalg.norm(face_normal)
        if norm_len < 1e-12:
            continue
        unit_normal = face_normal / norm_len

        # --- Build a local 2D frame (u, v) on the face plane ---
        if abs(unit_normal[2]) < 0.9:
            helper = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u_axis = np.cross(helper, unit_normal)
        u_axis /= np.linalg.norm(u_axis)
        v_axis = np.cross(unit_normal, u_axis)

        # --- Project the polygon to 2D ---
        origin = face_verts[0]
        vecs = face_verts - origin
        coords_2d = np.column_stack([vecs @ u_axis, vecs @ v_axis])

        # --- Triangulate (earcut for non-convex; fan as fallback) ---
        rings = np.array([k], dtype=np.uint32)
        tri_indices = _earcut.triangulate_float64(coords_2d, rings)

        # --- Collect triangles + areas ---
        for j in range(0, len(tri_indices), 3):
            i0, i1, i2 = tri_indices[j], tri_indices[j + 1], tri_indices[j + 2]
            p0, p1, p2 = face_verts[i0], face_verts[i1], face_verts[i2]
            area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))
            if area > 1e-12:
                v0_list.append(p0)
                v1_list.append(p1)
                v2_list.append(p2)
                area_list.append(area)

    # --- Degenerate fallback ---
    if len(area_list) == 0:
        if require_surface:
            raise ValueError("Mesh has no positive-area triangles")
        if len(vertices) == 0:
            return np.zeros((0, 3))
        idx = rng.choice(len(vertices), min(num_samples, len(vertices)), replace=True)
        return vertices[idx]

    v0_arr = np.asarray(v0_list)
    v1_arr = np.asarray(v1_list)
    v2_arr = np.asarray(v2_list)
    areas = np.asarray(area_list)
    probs = areas / areas.sum()

    # --- Globally sample triangles weighted by area ---
    chosen = rng.choice(len(areas), size=num_samples, p=probs)
    chosen_v0 = v0_arr[chosen]
    chosen_v1 = v1_arr[chosen]
    chosen_v2 = v2_arr[chosen]

    # --- Vectorized barycentric coordinates ---
    r1 = rng.random(num_samples)
    r2 = rng.random(num_samples)
    sqrt_r1 = np.sqrt(r1)
    u = 1.0 - sqrt_r1
    v = sqrt_r1 * (1.0 - r2)
    w = sqrt_r1 * r2

    points = (u[:, None] * chosen_v0
              + v[:, None] * chosen_v1
              + w[:, None] * chosen_v2)

    return points


def _sample_points_on_lines(vertices: np.ndarray,
                            lines,
                            num_samples: int = 10000) -> np.ndarray:
    """按线段长度加权在线框上均匀采样点。

    将每条线段视作端点 p1, p2 之间的均匀一维流形，采样点数按线段长度占
    总长的比例分配。degenerate (所有线段退化或越界) 时退回到在顶点集合上
    带替换采样。

    Args:
        vertices: (V, 3)
        lines:    array-like (E, 2) int - 端点索引对
        num_samples: 总采样点数

    Returns:
        points: (num_samples, 3)
    """
    if len(vertices) == 0:
        return np.zeros((0, 3))
    arr = np.asarray(lines).reshape(-1, 2).astype(np.int64)
    if len(arr) == 0:
        return np.zeros((0, 3))

    # 过滤越界 / 自环
    valid = ((arr[:, 0] >= 0) & (arr[:, 1] >= 0)
             & (arr[:, 0] < len(vertices)) & (arr[:, 1] < len(vertices))
             & (arr[:, 0] != arr[:, 1]))
    arr = arr[valid]
    if len(arr) == 0:
        return np.zeros((0, 3))

    p1 = vertices[arr[:, 0]].astype(np.float64)
    p2 = vertices[arr[:, 1]].astype(np.float64)
    seg_lengths = np.linalg.norm(p2 - p1, axis=1)
    total_len = seg_lengths.sum()
    if total_len < 1e-12:
        idx = np.random.choice(len(vertices),
                               min(num_samples, len(vertices)),
                               replace=True)
        return vertices[idx].astype(np.float64)

    probs = seg_lengths / total_len
    chosen = np.random.choice(len(arr), size=num_samples, p=probs)
    t = np.random.rand(num_samples)[:, None]
    return p1[chosen] * (1.0 - t) + p2[chosen] * t


def chamfer_distance(pred_vertices: np.ndarray,
                     pred_faces: List[List[int]],
                     gt_vertices: np.ndarray,
                     gt_faces: List[List[int]],
                     num_samples: int = 10000
                     ) -> Dict[str, float]:
    """
    Chamfer Distance between predicted and GT mesh surfaces.

    Samples points on both surfaces and computes bidirectional
    average nearest-neighbor distance.

    CD = mean(min_dist(pred→gt)) + mean(min_dist(gt→pred))

    Args:
        pred_vertices, pred_faces: predicted mesh
        gt_vertices, gt_faces: ground truth mesh
        num_samples: points to sample on each surface

    Returns:
        dict with: chamfer_distance, chamfer_pred_to_gt, chamfer_gt_to_pred
    """
    pred_points = _sample_points_on_mesh(pred_vertices, pred_faces, num_samples)
    gt_points = _sample_points_on_mesh(gt_vertices, gt_faces, num_samples)

    if len(pred_points) == 0 or len(gt_points) == 0:
        return {
            "chamfer_distance": float('inf'),
            "chamfer_pred_to_gt": float('inf'),
            "chamfer_gt_to_pred": float('inf'),
        }

    tree_gt = KDTree(gt_points)
    tree_pred = KDTree(pred_points)

    dist_pred_to_gt, _ = tree_gt.query(pred_points)
    dist_gt_to_pred, _ = tree_pred.query(gt_points)

    cd_pred_to_gt = float(np.mean(dist_pred_to_gt))
    cd_gt_to_pred = float(np.mean(dist_gt_to_pred))
    cd = cd_pred_to_gt + cd_gt_to_pred

    return {
        "chamfer_distance": cd,
        "chamfer_pred_to_gt": cd_pred_to_gt,
        "chamfer_gt_to_pred": cd_gt_to_pred,
    }


def chamfer_distance_lines(pred_vertices: np.ndarray,
                            pred_lines,
                            gt_vertices: np.ndarray,
                            gt_lines,
                            num_samples: int = 10000
                            ) -> Dict[str, float]:
    """Chamfer Distance between predicted and GT wireframes.

    用 _sample_points_on_lines 沿线段按长度加权均匀采样, 之后双向 NN 距离。
    """
    pred_points = _sample_points_on_lines(pred_vertices, pred_lines, num_samples)
    gt_points = _sample_points_on_lines(gt_vertices, gt_lines, num_samples)

    if len(pred_points) == 0 or len(gt_points) == 0:
        return {
            "chamfer_distance": float('inf'),
            "chamfer_pred_to_gt": float('inf'),
            "chamfer_gt_to_pred": float('inf'),
        }

    tree_gt = KDTree(gt_points)
    tree_pred = KDTree(pred_points)

    dist_pred_to_gt, _ = tree_gt.query(pred_points)
    dist_gt_to_pred, _ = tree_pred.query(gt_points)

    cd_pred_to_gt = float(np.mean(dist_pred_to_gt))
    cd_gt_to_pred = float(np.mean(dist_gt_to_pred))
    return {
        "chamfer_distance": cd_pred_to_gt + cd_gt_to_pred,
        "chamfer_pred_to_gt": cd_pred_to_gt,
        "chamfer_gt_to_pred": cd_gt_to_pred,
    }


def hausdorff_distance(pred_vertices: np.ndarray,
                       pred_faces: List[List[int]],
                       gt_vertices: np.ndarray,
                       gt_faces: List[List[int]],
                       num_samples: int = 10000,
                       percentile: float = 95.0
                       ) -> Dict[str, float]:
    """
    Hausdorff Distance between predicted and GT mesh surfaces.

    Computes both exact HD (max) and robust HD (percentile-based).
    Recommend using HD_95 (percentile=95) to avoid outlier sensitivity.

    Args:
        pred_vertices, pred_faces: predicted mesh
        gt_vertices, gt_faces: ground truth mesh
        num_samples: points to sample on each surface
        percentile: percentile for robust HD (default 95)

    Returns:
        dict with: hausdorff_distance, hausdorff_95 (or specified percentile)
    """
    pred_points = _sample_points_on_mesh(pred_vertices, pred_faces, num_samples)
    gt_points = _sample_points_on_mesh(gt_vertices, gt_faces, num_samples)

    if len(pred_points) == 0 or len(gt_points) == 0:
        return {
            "hausdorff_distance": float('inf'),
            f"hausdorff_{int(percentile)}": float('inf'),
        }

    tree_gt = KDTree(gt_points)
    tree_pred = KDTree(pred_points)

    dist_pred_to_gt, _ = tree_gt.query(pred_points)
    dist_gt_to_pred, _ = tree_pred.query(gt_points)

    hd_pred_to_gt = float(np.max(dist_pred_to_gt))
    hd_gt_to_pred = float(np.max(dist_gt_to_pred))
    hd = max(hd_pred_to_gt, hd_gt_to_pred)

    hd_p_pred = float(np.percentile(dist_pred_to_gt, percentile))
    hd_p_gt = float(np.percentile(dist_gt_to_pred, percentile))
    hd_p = max(hd_p_pred, hd_p_gt)

    return {
        "hausdorff_distance": hd,
        f"hausdorff_{int(percentile)}": hd_p,
    }


def hausdorff_distance_lines(pred_vertices: np.ndarray,
                              pred_lines,
                              gt_vertices: np.ndarray,
                              gt_lines,
                              num_samples: int = 10000,
                              percentile: float = 95.0
                              ) -> Dict[str, float]:
    """Hausdorff Distance between predicted and GT wireframes (线段版)。"""
    pred_points = _sample_points_on_lines(pred_vertices, pred_lines, num_samples)
    gt_points = _sample_points_on_lines(gt_vertices, gt_lines, num_samples)

    if len(pred_points) == 0 or len(gt_points) == 0:
        return {
            "hausdorff_distance": float('inf'),
            f"hausdorff_{int(percentile)}": float('inf'),
        }

    tree_gt = KDTree(gt_points)
    tree_pred = KDTree(pred_points)

    dist_pred_to_gt, _ = tree_gt.query(pred_points)
    dist_gt_to_pred, _ = tree_pred.query(gt_points)

    hd_pred_to_gt = float(np.max(dist_pred_to_gt))
    hd_gt_to_pred = float(np.max(dist_gt_to_pred))
    hd = max(hd_pred_to_gt, hd_gt_to_pred)

    hd_p_pred = float(np.percentile(dist_pred_to_gt, percentile))
    hd_p_gt = float(np.percentile(dist_gt_to_pred, percentile))
    hd_p = max(hd_p_pred, hd_p_gt)

    return {
        "hausdorff_distance": hd,
        f"hausdorff_{int(percentile)}": hd_p,
    }


# =============================================================================
def evaluate_polygon(pred_vertices: np.ndarray,
                     pred_faces: List[List[int]],
                     gt_vertices: np.ndarray,
                     gt_faces: List[List[int]],
                     corner_thresh: float = 0.1,
                     num_samples: int = 10000
                     ) -> Dict[str, float]:
    """
    Run all polygon-based metrics and return a unified results dictionary.

    Args:
        pred_vertices: (M, 3) predicted vertex coordinates
        pred_faces: list of polygon faces (vertex index lists)
        gt_vertices: (N, 3) ground truth vertex coordinates
        gt_faces: list of polygon faces
        corner_thresh: distance threshold for corner/edge matching
        num_samples: surface sampling count for Chamfer/Hausdorff

    Returns:
        dict with all metric values
    """
    results = {}
    results.update(corner_precision_recall_f1(pred_vertices, gt_vertices, corner_thresh))
    results["aco"] = average_corner_offset(pred_vertices, gt_vertices, corner_thresh)
    results.update(edge_precision_recall_f1(
        pred_vertices, pred_faces, gt_vertices, gt_faces, corner_thresh
    ))
    results["wed"] = wireframe_edit_distance(
        pred_vertices, pred_faces, gt_vertices, gt_faces, corner_thresh
    )
    results.update(chamfer_distance(
        pred_vertices, pred_faces, gt_vertices, gt_faces, num_samples
    ))
    results.update(hausdorff_distance(
        pred_vertices, pred_faces, gt_vertices, gt_faces, num_samples, 95.0
    ))
    return results
