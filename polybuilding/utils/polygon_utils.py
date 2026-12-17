"""
多边形 / 环 (ring) 相关的几何工具与 OBJ I/O。

包含:
  - 环 → 边 转换 (rings_to_lines)
  - OBJ / 点云保存 (SaveWireframe, SavePolyModel, SaveRingLines, SavePointCloud)
  - 法向量后处理 (fix_face_normals_outward)
  - 多边形网格清洗:共线退化点移除 + 共面相邻面合并 (clean_polygon_mesh)
"""

import numpy as np
from scipy.spatial import cKDTree


def rings_to_lines(rings):
    """
    将 rings 展开为去重后的 lines（边）。

    Args:
        rings: list of array-like，每个元素为一个环的顶点索引序列。
               环首尾隐式相连（最后一个顶点 -> 第一个顶点）。

    Returns:
        lines (np.ndarray): 形状 (E, 2)，去重后的无向边，每行 [u, v] 且 u < v。
    """
    seen = set()
    lines_list = []
    for ring in rings:
        ring = list(ring)
        n = len(ring)
        for i in range(n):
            u, v = ring[i], ring[(i + 1) % n]  # (i+1)%n 处理首尾隐式连接
            key = (min(u, v), max(u, v))
            if key not in seen:
                seen.add(key)
                lines_list.append(list(key))
    if len(lines_list) == 0:
        return np.empty((0, 2), dtype=np.int32)
    return np.array(lines_list, dtype=np.int32)


# =============================================================================
# OBJ / 点云 I/O
# =============================================================================

def SaveWireframe(vertices, lines, save_path):
    with open(save_path, 'w') as f:
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for l in lines:
            line_str = ' '.join(str(idx) for idx in l)
            f.write(f"l {line_str}\n")


def SavePolyModel(vertices, polys, save_path):
    with open(save_path, 'w') as f:
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for l in polys:
            line_str = ' '.join(str(idx) for idx in l)
            f.write(f"f {line_str}\n")


def SaveRingLines(vertices, rings, save_path):
    _lines = []
    for _r in rings:
        _l = np.stack([_r, np.roll(_r, -1)]).T
        _lines.append(_l)
    _lines = np.concatenate(_lines, axis=0)
    SaveWireframe(vertices, _lines, save_path)


def SavePointCloud(points, save_path):
    np.savetxt(save_path, points, fmt="%.6f")


# =============================================================================
# 法向量朝外修正
# =============================================================================

def fix_face_normals_outward(vertices, rings):
    """
    后处理：修正面法向量方向，使其一致朝外。

    训练时 _canonicalize_ring() 强制所有面法线在主导轴上为正方向，
    导致推理生成的模型约一半面的法线朝内。
    此函数利用网格质心判断每个面的法线应朝外，若朝内则翻转 ring 的遍历顺序。

    Args:
        vertices: np.array [N, 3]
        rings: list of list of int (0-indexed vertex indices)
    Returns:
        fixed_rings: list of list of int
    """
    if len(vertices) == 0 or len(rings) == 0:
        return rings

    # 计算网格质心
    centroid = vertices.mean(axis=0)

    fixed_rings = []
    for ring in rings:
        ring_arr = np.array(ring)
        coords = vertices[ring_arr]  # [M, 3]

        # 计算面法线 (3D vector area method)
        coords_next = np.roll(coords, -1, axis=0)
        cross_products = np.cross(coords, coords_next)
        normal = np.sum(cross_products, axis=0)

        # 面中心到质心的向量
        face_center = coords.mean(axis=0)
        outward_dir = face_center - centroid

        # 如果法线与朝外方向的点积为负，说明法线朝内，需要翻转
        if np.dot(normal, outward_dir) < 0:
            ring = [ring[0]] + ring[1:][::-1]

        fixed_rings.append(ring)

    return fixed_rings


# =============================================================================
# 底面补全
# =============================================================================

def close_bottom_faces(verts, faces, z_tolerance=None):
    """补全模型底面，返回包含原 faces 与新增底面 faces 的列表（0-indexed）。

    步骤：找边界边 → 筛底部边 → 串成环 → 法线朝 -Z。
    """
    # 1. 边引用计数 → 边界边
    edge_count = {}
    for face in faces:
        m = len(face)
        for i in range(m):
            a, b = int(face[i]), int(face[(i + 1) % m])
            key = (a, b) if a < b else (b, a)
            edge_count[key] = edge_count.get(key, 0) + 1
    boundary = {e for e, c in edge_count.items() if c == 1}
    if not boundary:
        return [list(map(int, f)) for f in faces]

    # 2. 筛底部边
    z_min = float(verts[:, 2].min())
    z_max = float(verts[:, 2].max())
    if z_tolerance is None:
        z_tolerance = max((z_max - z_min) * 0.01, 1e-6)
    bottom_edges = set()
    for (a, b) in boundary:
        if abs(verts[a, 2] - z_min) <= z_tolerance and abs(verts[b, 2] - z_min) <= z_tolerance:
            bottom_edges.add((a, b))
    if not bottom_edges:
        return [list(map(int, f)) for f in faces]

    # 3. 边串成环
    adj = {}
    for a, b in bottom_edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    visited = set()
    loops = []
    for v0 in list(adj.keys()):
        for nb0 in adj[v0]:
            e0 = (v0, nb0) if v0 < nb0 else (nb0, v0)
            if e0 in visited:
                continue
            visited.add(e0)
            loop = [v0]
            prev, cur = v0, nb0
            while cur != v0:
                loop.append(cur)
                nxt = None
                for nb in adj[cur]:
                    if nb == prev:
                        continue
                    e = (cur, nb) if cur < nb else (nb, cur)
                    if e in visited:
                        continue
                    nxt = nb
                    break
                if nxt is None:
                    break  # 环未闭合，放弃延伸
                visited.add((cur, nxt) if cur < nxt else (nxt, cur))
                prev, cur = cur, nxt
            if len(loop) >= 3:
                loops.append(loop)

    # 4. 生成底面，确保 XY 投影顺时针 → 法线 -Z
    new_faces = [list(map(int, f)) for f in faces]
    for loop in loops:
        x = verts[loop, 0]
        y = verts[loop, 1]
        area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        if area > 0:               # CCW → 法线 +Z，需要反向
            loop = loop[::-1]
        new_faces.append([int(v) for v in loop])
    return new_faces


# =============================================================================
# 法向量估计
# =============================================================================

def estimate_normals_pca(pts, k=30):
    """基于 KDTree+PCA 的法向估计：每个点的 k 近邻协方差矩阵的最小特征向量。"""
    n = pts.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    k = int(min(k, n))
    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=k)
    if k == 1:
        idx = idx[:, None]
    nbrs = pts[idx]                                 # (n, k, 3)
    nbrs = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', nbrs, nbrs)     # (n, 3, 3)
    _, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]                      # 最小特征值对应的向量
    return normals.astype(np.float32)


# =============================================================================
# 点云固定采样
# =============================================================================

def farthest_point_sample_np(xyz, npoint):
    """xyz: (N, 3) → 返回 (npoint,) 索引。"""
    N = xyz.shape[0]
    centroids = np.zeros(npoint, dtype=np.int64)
    distance = np.full(N, 1e10, dtype=np.float64)
    farthest = int(np.random.randint(0, N))
    for i in range(npoint):
        centroids[i] = farthest
        c = xyz[farthest]
        dist = np.sum((xyz - c) ** 2, axis=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = int(np.argmax(distance))
    return centroids


def fix_sampling(points, fix_cnt, feats=None, is_normal=True):
    """将点云固定到 fix_cnt 个：多则 FPS 下采样，少则 KNN 中心点上采样。

    points: (N, 3); feats: (N, C) 可选
    """
    n = points.shape[0]
    if n == fix_cnt:
        return (points, feats) if feats is not None else points

    if n > fix_cnt:
        idx = farthest_point_sample_np(points, fix_cnt)
        points = points[idx]
        if feats is not None:
            feats = feats[idx]
    else:
        k = 5
        while points.shape[0] < fix_cnt:
            tree = cKDTree(points)
            kk = min(k, points.shape[0])
            _, idxs = tree.query(points, k=kk)
            if kk == 1:
                idxs = idxs[:, None]
            new_pts = points[idxs].mean(axis=1)
            new_feats_block = None
            if feats is not None:
                new_feats_block = feats[idxs].mean(axis=1)
                if is_normal:
                    norms = np.linalg.norm(new_feats_block, axis=-1, keepdims=True)
                    norms = np.maximum(norms, 1e-12)
                    new_feats_block = new_feats_block / norms
            need = fix_cnt - points.shape[0]
            if new_pts.shape[0] >= need:
                points = np.concatenate([points, new_pts[:need]], axis=0)
                if feats is not None:
                    feats = np.concatenate([feats, new_feats_block[:need]], axis=0)
            else:
                points = np.concatenate([points, new_pts], axis=0)
                if feats is not None:
                    feats = np.concatenate([feats, new_feats_block], axis=0)
                k += 3
    return (points, feats) if feats is not None else points


# =============================================================================
# 多边形网格清洗：共线退化点移除 + 共面相邻面合并
# =============================================================================

def _ring_normal_newell(ring, vertices):
    """
    使用 Newell's method 计算多边形（含非凸）的单位法向量。
    """
    pts = np.asarray(vertices)[ring]
    n = len(pts)
    if n < 3:
        return np.array([0.0, 0.0, 1.0])
    normal = np.zeros(3, dtype=np.float64)
    for i in range(n):
        cur = pts[i]
        nxt = pts[(i + 1) % n]
        normal[0] += (cur[1] - nxt[1]) * (cur[2] + nxt[2])
        normal[1] += (cur[2] - nxt[2]) * (cur[0] + nxt[0])
        normal[2] += (cur[0] - nxt[0]) * (cur[1] + nxt[1])
    norm_len = np.linalg.norm(normal)
    if norm_len < 1e-12:
        return np.array([0.0, 0.0, 1.0])
    return normal / norm_len


def _compute_vertex_degree(rings):
    """
    统计每个顶点在 ring 边图中的度数（不同邻居顶点的数量）。

    度 ≥ 3 的顶点是 T-junction / 多面汇聚点，不能在共线清洗中被移除，
    否则会破坏其他 ring 沿该顶点的拓扑连接，导致后续共面合并失败。
    """
    neighbors = {}
    for ring in rings:
        n = len(ring)
        if n < 2:
            continue
        for i in range(n):
            u = int(ring[i])
            v = int(ring[(i + 1) % n])
            if u == v:
                continue
            neighbors.setdefault(u, set()).add(v)
            neighbors.setdefault(v, set()).add(u)
    return {v: len(nbrs) for v, nbrs in neighbors.items()}


def _remove_collinear_in_ring(
    ring,
    vertices,
    angle_deg,
    short_edge_len=None,
    long_edge_len=None,
    angle_deg_short=None,
    angle_deg_long=None,
    protected=None,
):
    """
    迭代地移除环中位于其前后顶点连线上的退化顶点。

    判定逻辑（角度 + 长度自适应）：
      令 L = min(|e1|, |e2|)，即两条出边中较短的那一条。
      角度阈值 angle_thresh 按 L 在 [short_edge_len, long_edge_len] 区间内
      在 [angle_deg_short, angle_deg_long] 之间线性插值：
        - L <= short_edge_len:  thresh = angle_deg_short  (短边宽容，更大阈值)
        - L >= long_edge_len:   thresh = angle_deg_long   (长边严格，更小阈值)
        - 中间:                 线性插值
      若未提供 short/long 参数，则退化为固定阈值 = angle_deg。

    然后比较 angle(prev->curr, curr->next) < thresh，且 curr 不在 protected 集合内
    （T-junction / 多面汇聚点必须保留以维持全局拓扑）。

    用 arctan2(|cross|, dot) 计算角度：
      - 数值稳定，全 [0°, 180°] 范围都有效；
      - dot < 0 时角度 > 90°（U-turn 退化），不会进入"小于 thresh"分支。

    迭代直至无可移除点；若最终顶点数 < 3，返回空列表。

    Args:
        angle_deg (float): 固定阈值后备值；当 short/long 自适应参数未提供时使用。
        short_edge_len (float | None): 自适应区间下界（与坐标量纲一致）。
        long_edge_len  (float | None): 自适应区间上界。
        angle_deg_short (float | None): 短边对应的宽容角度阈值（默认 = 5*angle_deg）。
        angle_deg_long  (float | None): 长边对应的严格角度阈值（默认 = angle_deg）。
        protected (set[int] | None): 全局受保护顶点集合（通常是度 >= 3 的顶点）。
            为 None 时不做保护。
    """
    ring = list(ring)
    vertices = np.asarray(vertices)
    if protected is None:
        protected = set()

    # 是否启用自适应阈值
    adaptive = short_edge_len is not None and long_edge_len is not None
    if adaptive:
        if angle_deg_short is None:
            angle_deg_short = angle_deg * 5.0
        if angle_deg_long is None:
            angle_deg_long = angle_deg
        thresh_short_rad = np.deg2rad(angle_deg_short)
        thresh_long_rad = np.deg2rad(angle_deg_long)
        # 防止 long_edge_len <= short_edge_len 引发除零
        len_span = max(long_edge_len - short_edge_len, 1e-12)
    else:
        fixed_thresh_rad = np.deg2rad(angle_deg)

    def _angle_thresh_for(L):
        if not adaptive:
            return fixed_thresh_rad
        if L <= short_edge_len:
            return thresh_short_rad
        if L >= long_edge_len:
            return thresh_long_rad
        # 线性插值: 在 [short_edge_len, long_edge_len] 上
        # 从 thresh_short_rad 平滑下降到 thresh_long_rad
        t = (L - short_edge_len) / len_span
        return thresh_short_rad + t * (thresh_long_rad - thresh_short_rad)

    while True:
        n = len(ring)
        if n < 3:
            return []
        new_ring = []
        changed = False
        for i in range(n):
            vid = int(ring[i])
            prev_p = vertices[ring[(i - 1) % n]]
            curr_p = vertices[ring[i]]
            next_p = vertices[ring[(i + 1) % n]]
            e1 = curr_p - prev_p
            e2 = next_p - curr_p
            l1 = np.linalg.norm(e1)
            l2 = np.linalg.norm(e2)
            if l1 < 1e-12 or l2 < 1e-12:
                # 重合点：直接移除当前点（即使是 T-junction 也无意义）
                changed = True
                continue
            # T-junction / 多面汇聚点：必须保留，否则破坏全局拓扑
            if vid in protected:
                new_ring.append(ring[i])
                continue

            cross_norm = float(np.linalg.norm(np.cross(e1, e2)))
            dot = float(np.dot(e1, e2))
            angle_rad = np.arctan2(cross_norm, dot)  # ∈ [0, π]

            # 用两条出边中较短者作为特征长度，决定本次判定的角度阈值
            L = min(l1, l2)
            angle_thresh_rad = _angle_thresh_for(L)
            if angle_rad < angle_thresh_rad:
                changed = True
                continue
            new_ring.append(ring[i])
        ring = new_ring
        if not changed:
            return ring


def _merge_two_rings_along_edge(ring_a, ring_b, u, v):
    """
    沿共享边 (u, v) 合并两个环。

    返回合并后的新环（顶点索引列表）；若无法干净合并（找不到边、出现重复顶点等）返回 None。
    """
    n = len(ring_a)
    m = len(ring_b)

    # 在 A 中定位 (u, v)，并使其方向为 u → v
    ia = None
    for i in range(n):
        a, b = ring_a[i], ring_a[(i + 1) % n]
        if (a, b) == (u, v):
            ia = i
            break
        if (a, b) == (v, u):
            ia = i
            u, v = v, u
            break
    if ia is None:
        return None

    # 在 B 中定位 (v, u)；若不存在则翻转 B 后再找
    ib = None
    for j in range(m):
        a, b = ring_b[j], ring_b[(j + 1) % m]
        if (a, b) == (v, u):
            ib = j
            break
    if ib is None:
        ring_b = list(reversed(ring_b))
        for j in range(m):
            a, b = ring_b[j], ring_b[(j + 1) % m]
            if (a, b) == (v, u):
                ib = j
                break
        if ib is None:
            return None

    # ring_b[ib] = v, ring_b[(ib+1)%m] = u
    # 取 B 中绕开共享边的另一段路径：从 (ib+2) 起，长度 m-2
    b_path = [ring_b[(ib + 2 + k) % m] for k in range(m - 2)]

    # A[:ia+1] 以 u 结尾；接上 b_path；再接 A[ia+1:] 从 v 开始
    merged = list(ring_a[: ia + 1]) + b_path + list(ring_a[ia + 1 :])

    # 合法性：不允许出现重复顶点（共享多于一条边、或出现自交叉）
    if len(set(merged)) != len(merged) or len(merged) < 3:
        return None
    return merged


def _merge_two_rings_fill_hole(ring_a, ring_b, vertices):
    """
    合并共享 ≥2 条边的两个共面环，只保留外环（丢弃内部空洞）。

    算法：
      1. 找到两个环之间所有的共享边（无向）。
      2. 删除共享边后，每个环被切成若干段"路径"（path segment）。
      3. 在共享端点处将 A 的路径段和 B 的路径段首尾相连，形成若干闭合环。
      4. 返回周长最大的那个环（外环），丢弃其余（空洞）。

    Args:
        ring_a, ring_b: list[int]，两个环的顶点索引序列。
        vertices: np.ndarray (N, 3)，顶点坐标，用于计算周长。

    Returns:
        list[int] | None: 外环的顶点序列；若无法正确合并则返回 None。
    """
    set_a = set()
    n_a = len(ring_a)
    for i in range(n_a):
        u, v = ring_a[i], ring_a[(i + 1) % n_a]
        set_a.add((min(u, v), max(u, v)))

    set_b = set()
    n_b = len(ring_b)
    for i in range(n_b):
        u, v = ring_b[i], ring_b[(i + 1) % n_b]
        set_b.add((min(u, v), max(u, v)))

    shared_edges = set_a & set_b
    if len(shared_edges) < 2:
        return None  # 单条共享边应走标准路径

    # ---- 统一绕序：确保 ring_b 在共享边上与 ring_a 方向相反 ----
    # 正确的流形相邻面在共享边上遍历方向相反（A: u→v, B: v→u）。
    # 如果方向相同，翻转 ring_b。
    for i in range(n_a):
        u_a, v_a = ring_a[i], ring_a[(i + 1) % n_a]
        if (min(u_a, v_a), max(u_a, v_a)) in shared_edges:
            # 检查 ring_b 中这条边的方向
            for j in range(n_b):
                u_b, v_b = ring_b[j], ring_b[(j + 1) % n_b]
                if (min(u_b, v_b), max(u_b, v_b)) == (min(u_a, v_a), max(u_a, v_a)):
                    if (u_a, v_a) == (u_b, v_b):
                        # 同向 → 翻转 ring_b
                        ring_b = list(reversed(ring_b))
                        n_b = len(ring_b)
                    break
            break

    # ---- 辅助：把一个有向环按共享边切成路径段 ----
    def _split_ring(ring):
        n = len(ring)
        segments = []
        seg = []
        for i in range(n):
            u, v = ring[i], ring[(i + 1) % n]
            key = (min(u, v), max(u, v))
            seg.append(ring[i])
            if key in shared_edges:
                # 这条边是共享边：当前段以 u 结尾，下一段从 v 开始
                segments.append(seg)
                seg = []
        # 把最后的尾巴拼到第一段前面（因为环是循环的）
        if seg:
            if segments:
                segments[0] = seg + segments[0]
            else:
                segments.append(seg)
        return segments

    segs_a = _split_ring(ring_a)
    segs_b = _split_ring(ring_b)

    # ---- 在共享端点处将路径段首尾拼接成闭合环 ----
    # 每段 seg 的 end = seg[-1] 等于下一段的 start = seg[0]（共享顶点），
    # 拼接时跳过后续段的 seg[0] 以避免重复。
    all_segs = [s for s in segs_a + segs_b if len(s) >= 1]

    # start_vertex -> segment index
    start_map = {}
    for idx, seg in enumerate(all_segs):
        start_map.setdefault(seg[0], []).append(idx)

    used = [False] * len(all_segs)
    loops = []

    for start_idx in range(len(all_segs)):
        if used[start_idx]:
            continue
        loop_verts = list(all_segs[start_idx])
        used[start_idx] = True

        while True:
            tail = loop_verts[-1]
            # 找起点 == tail 且未使用的段
            found = None
            for j in start_map.get(tail, []):
                if not used[j]:
                    found = j
                    break
            if found is None:
                break
            used[found] = True
            # 跳过 seg[0]（与 tail 重复），追加 seg[1:]
            loop_verts.extend(all_segs[found][1:])

        if len(loop_verts) >= 3:
            # 去除可能的首尾重复
            if loop_verts[0] == loop_verts[-1]:
                loop_verts = loop_verts[:-1]
            if len(loop_verts) >= 3:
                loops.append(loop_verts)

    if not loops:
        return None

    # 返回周长最大的环（外环）
    def _perimeter(loop):
        pts = np.asarray(vertices)
        total = 0.0
        n = len(loop)
        for i in range(n):
            total += float(np.linalg.norm(pts[loop[i]] - pts[loop[(i + 1) % n]]))
        return total

    outer = max(loops, key=_perimeter)
    if len(outer) < 3 or len(set(outer)) != len(outer):
        return None
    return outer


def _merge_coplanar_pass(vertices, rings, normal_eps, dist_eps, fill_holes=False):
    """
    单次扫描：尝试合并所有"共面 + 共享一条边"的相邻环对。

    Returns:
        new_rings (list): 合并后剩余的环
        merged_count (int): 本次合并掉的环数（即被吸并的对象数）
    """
    vertices = np.asarray(vertices)
    normals = [_ring_normal_newell(r, vertices) for r in rings]

    # 边 -> 引用该边的环索引列表
    edge_to_rings = {}
    for ri, ring in enumerate(rings):
        n = len(ring)
        for i in range(n):
            u, v = ring[i], ring[(i + 1) % n]
            key = (min(u, v), max(u, v))
            edge_to_rings.setdefault(key, []).append(ri)

    alive = [True] * len(rings)
    working = [list(r) for r in rings]
    merged_count = 0

    for edge, ring_list in edge_to_rings.items():
        # 只处理被恰好两个环共享的边（流形边）
        if len(ring_list) != 2:
            continue
        a, b = ring_list
        if a == b or not alive[a] or not alive[b]:
            continue

        na, nb = normals[a], normals[b]
        # 1) 法向量平行
        if abs(abs(float(np.dot(na, nb))) - 1.0) > normal_eps:
            continue
        # 2) B 的所有顶点到 A 平面的距离都很小
        p0 = vertices[working[a][0]]
        b_pts = vertices[working[b]]
        max_d = float(np.max(np.abs((b_pts - p0) @ na)))
        if max_d > dist_eps:
            continue

        u, v = edge
        new_ring = _merge_two_rings_along_edge(working[a], working[b], u, v)
        if new_ring is None:
            if fill_holes:
                new_ring = _merge_two_rings_fill_hole(working[a], working[b], vertices)
            if new_ring is None:
                continue

        working[a] = new_ring
        normals[a] = _ring_normal_newell(new_ring, vertices)
        alive[b] = False
        merged_count += 1

    new_rings = [working[i] for i in range(len(working)) if alive[i]]
    return new_rings, merged_count


def _compact_vertices(vertices, rings):
    """
    移除未被任何环引用的顶点，并 remap 索引。
    """
    vertices = np.asarray(vertices)
    used = sorted({int(v) for ring in rings for v in ring})
    if len(used) == len(vertices):
        return vertices, rings
    old_to_new = {old: new for new, old in enumerate(used)}
    new_vertices = vertices[used]
    new_rings = [[old_to_new[int(v)] for v in ring] for ring in rings]
    return new_vertices, new_rings


def _weld_duplicate_vertices(vertices, rings, eps):
    """
    将坐标相同（在 eps 容差内）的顶点合并到同一个索引，并 remap 所有 ring。

    这是清洗 / 合并阶段的前置必要步骤：很多 OBJ 导出工具会让相邻面各自存
    一份"共享角点"，导致几何上相邻的面在索引空间里看不到共享边，从而
    edge_to_rings 邻接构建失败、共面合并也找不到对方。

    Args:
        vertices (np.ndarray): (N, 3)
        rings (list[list[int]]): 顶点索引序列
        eps (float): 量化分桶尺寸；坐标差小于 eps 的点视为重合。

    Returns:
        new_vertices (np.ndarray): 去重后顶点
        new_rings (list[list[int]]): 索引已 remap
        merged_count (int): 被合并掉的重复顶点数（input - output）
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    n = len(vertices)
    if n == 0:
        return vertices, rings, 0

    # 量化到 eps 网格做 key；除以 eps 后取整即可，避免浮点哈希误差
    keys = np.round(vertices / eps).astype(np.int64)
    key_to_new = {}
    old_to_new = np.empty(n, dtype=np.int64)
    new_vertices_list = []
    for i in range(n):
        k = (int(keys[i, 0]), int(keys[i, 1]), int(keys[i, 2]))
        if k in key_to_new:
            old_to_new[i] = key_to_new[k]
        else:
            new_id = len(new_vertices_list)
            key_to_new[k] = new_id
            old_to_new[i] = new_id
            new_vertices_list.append(vertices[i])

    if len(new_vertices_list) == n:
        return vertices, rings, 0

    new_vertices = np.asarray(new_vertices_list, dtype=np.float64)
    # remap ring；同时去掉相邻重复（焊接后可能产生 ...A A...）
    new_rings = []
    for ring in rings:
        remapped = [int(old_to_new[int(v)]) for v in ring]
        dedup = []
        for v in remapped:
            if not dedup or dedup[-1] != v:
                dedup.append(v)
        # 处理首尾相邻重复
        if len(dedup) >= 2 and dedup[0] == dedup[-1]:
            dedup.pop()
        new_rings.append(dedup)
    return new_vertices, new_rings, n - len(new_vertices_list)


def clean_polygon_mesh(
    vertices,
    rings,
    remove_collinear=True,
    merge_coplanar=True,
    weld_duplicates=True,
    weld_eps=1e-6,
    collinear_angle_deg=1.0,
    collinear_short_edge_len=None,
    collinear_long_edge_len=None,
    collinear_angle_deg_short=None,
    collinear_angle_deg_long=None,
    coplanar_normal_eps=1e-3,
    coplanar_dist_eps=1e-3,
    coplanar_fill_holes=False,
    compact_vertices=True,
):
    """
    清洗多边形网格：(1) 移除环中的共线退化顶点；(2) 合并共面且共享边的相邻面。

    通过开关分别控制两种修复，且在合并后会再次清洗合并边界上新产生的共线点；
    最后可选地压缩掉未被引用的孤立顶点。

    Args:
        vertices (np.ndarray | list): 形状 (N, 3) 的顶点坐标。
        rings (list[list[int]]): 每个 ring 为顶点索引序列（首尾隐式相连）。
        remove_collinear (bool): 是否移除环中的共线点。默认 True。
        merge_coplanar (bool): 是否合并共面相邻面。默认 True。
        weld_duplicates (bool): 是否在最前面焊接坐标重合的顶点。默认 True；
            关闭后若输入存在重复顶点，共面合并会大概率失败。
        weld_eps (float): 焊接的坐标量化精度，坐标差小于 eps 视为同点。
        collinear_angle_deg (float): 共线判定的角度阈值，单位"度"。
            判定 prev->curr 与 curr->next 的夹角是否小于该阈值；越小越严格。
            默认 1.0° 对建筑物网格已经足够（基本只清掉真正退化的内插点）。
            注意：当下面 4 个 collinear_*_edge_len / *_short / *_long 都未提供时，
            退化为对所有边使用同一固定阈值 = collinear_angle_deg。
        collinear_short_edge_len / collinear_long_edge_len (float | None):
            自适应阈值的特征长度区间端点。L = min(|e1|, |e2|) 落在此区间外时
            分别使用 angle_deg_short / angle_deg_long，区间内做线性插值。
            两者必须同时提供才启用自适应。
        collinear_angle_deg_short / collinear_angle_deg_long (float | None):
            自适应区间两端的角度阈值。short 对应短边的宽容阈值（一般更大），
            long 对应长边的严格阈值（一般更小）。未提供时分别取
            5*collinear_angle_deg 和 collinear_angle_deg。
        coplanar_normal_eps (float): 法向量平行判定阈值，1 - |dot(na, nb)| < eps。
        coplanar_dist_eps (float): 平面距离判定阈值（与坐标量纲一致）。
        coplanar_fill_holes (bool): 当两个共面环共享 ≥2 条边时（合并后会产生回字形
            空洞），是否忽略内部空洞只保留外环。默认 False（遇到多共享边则跳过不合并）。
        compact_vertices (bool): 是否在最后移除未被引用的顶点。

    Returns:
        new_vertices (np.ndarray): 清洗后顶点。
        new_rings (list[list[int]]): 清洗后的环列表（每环 >= 3 个顶点）。
        info (dict): 统计信息，含 removed_collinear、merged_faces、dropped_rings、
                     compacted_vertices 等。
    """
    vertices = np.asarray(vertices, dtype=np.float64).copy()
    rings = [list(r) for r in rings]

    info = {
        "input_vertices": len(vertices),
        "input_rings": len(rings),
        "welded_vertices": 0,
        "removed_collinear": 0,
        "merged_faces": 0,
        "dropped_rings": 0,
        "compacted_vertices": 0,
    }

    # 0) 焊接重复顶点（必须最先做：否则后续的 edge_to_rings 邻接构建会因
    #    "几何相同但索引不同的端点"而漏掉真实的共享边）
    if weld_duplicates:
        vertices, rings, welded = _weld_duplicate_vertices(vertices, rings, weld_eps)
        info["welded_vertices"] = welded
        # 焊接后可能让某个 ring 的有效顶点数 < 3（极端退化），过滤掉
        rings = [r for r in rings if len(r) >= 3]
        info["dropped_rings"] += info["input_rings"] - len(rings)

    def _collinear_pass(rings_in):
        """对全部 ring 做一次共线清洗，返回 (cleaned_rings, removed, dropped)。"""
        # 关键：每次重算受保护点（合并会改变全局度数）
        degree = _compute_vertex_degree(rings_in)
        protected = {v for v, d in degree.items() if d >= 3}
        cleaned_local = []
        removed_local = 0
        dropped_local = 0
        for r in rings_in:
            n_before = len(r)
            r2 = _remove_collinear_in_ring(
                r, vertices, collinear_angle_deg,
                short_edge_len=collinear_short_edge_len,
                long_edge_len=collinear_long_edge_len,
                angle_deg_short=collinear_angle_deg_short,
                angle_deg_long=collinear_angle_deg_long,
                protected=protected,
            )
            removed_local += max(0, n_before - len(r2))
            if len(r2) >= 3:
                cleaned_local.append(r2)
            else:
                dropped_local += 1
        return cleaned_local, removed_local, dropped_local

    def _collinear_until_stable(rings_in):
        """
        反复调用 _collinear_pass 直到没有新的移除。

        必要性：
          单次 _collinear_pass 在开头算一次度数，pass 内部 ring1 的清洗会
          改变其他 ring 引用顶点的全局度数（A-M-B 变成 A-B 后，M 直接消失），
          原本被 protected 拦下的 T-junction 在下一轮可能就变成度=2 可移除点。
          只有反复 pass 直到不动点，才能让"级联共线"被完全清掉。
        """
        total_removed = 0
        total_dropped = 0
        while True:
            rings_in, removed, dropped = _collinear_pass(rings_in)
            total_removed += removed
            total_dropped += dropped
            if removed == 0 and dropped == 0:
                break
        return rings_in, total_removed, total_dropped

    # 1) 初次共线点清洗（迭代到不动点）
    if remove_collinear:
        rings, removed, dropped = _collinear_until_stable(rings)
        info["removed_collinear"] += removed
        info["dropped_rings"] += dropped

    # 2) 迭代式共面合并；每次合并后再次清洗共线点，直到没有新合并发生。
    #    每次合并都可能在合并边界产生新的共线点（A、B 在共享边端点处的两条
    #    出边在合并后变成同一条直线上的两段），所以必须穿插清洗。
    if merge_coplanar:
        any_merged = False
        while True:
            rings, merged_count = _merge_coplanar_pass(
                vertices, rings, coplanar_normal_eps, coplanar_dist_eps,
                fill_holes=coplanar_fill_holes,
            )
            if merged_count == 0:
                break
            any_merged = True
            info["merged_faces"] += merged_count
            if remove_collinear:
                rings, removed, dropped = _collinear_until_stable(rings)
                info["removed_collinear"] += removed
                info["dropped_rings"] += dropped

        # 最终再做一次共线清洗，作为合并阶段结束后的兜底（防御性 no-op 友好）：
        # 即便循环内每次合并后都清过，也保证最终 ring 上一定不残留可移除的共线点。
        if any_merged and remove_collinear:
            rings, removed, dropped = _collinear_until_stable(rings)
            info["removed_collinear"] += removed
            info["dropped_rings"] += dropped
    
    # 3) 顶点压缩
    if compact_vertices:
        n_before = len(vertices)
        vertices, rings = _compact_vertices(vertices, rings)
        info["compacted_vertices"] = n_before - len(vertices)
    
    # if remove_collinear:
    #     rings, removed, dropped = _collinear_until_stable(rings)
    #     info["removed_collinear"] += removed
    #     info["dropped_rings"] += dropped

    info["output_vertices"] = len(vertices)
    info["output_rings"] = len(rings)
    return vertices, rings, info
