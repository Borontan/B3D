"""dataset 公共工具函数.

包含所有 dataset 脚本共用的:
    - 点云采样 / 数据增强 (sample_surface_points, rotate_)
    - Ring 邻接构建 (build_ring_adjacency)
    - Ring 顺序策略 (建筑感知 / 面索引 / 随机 / 最近邻) + 统一入口 compute_ring_order
    - 顶点/环 量化-去重-排序规范化 (sort_vertices_and_rings)

v1/v4 tokenization 的编解码 (detokenize / detoken_ring / tokenize_rings_v4 /
detokenize_rings_v4) 现归属 polybuilding.utils.token_vocab.
"""

import numpy as np
import trimesh


# ============================================================
# 点云采样 / 数据增强
# ============================================================

def sample_surface_points(vertices, faces, sample_num=4096):
    scene_mesh = trimesh.Trimesh(
        vertices=vertices, faces=faces, force="mesh", merge_primitives=True
    )

    points, face_idx = scene_mesh.sample(sample_num, return_index=True)
    normals = scene_mesh.face_normals[face_idx]

    points = points.astype(np.float16)
    points = np.clip(points, -0.9995, 0.9995)
    normals = normals.astype(np.float16)

    pc_normal = np.concatenate([points, normals], axis=-1)
    return pc_normal


def rotate_(vertices, points, normal, *, return_matrix=False):
    """绕 Y 轴随机旋转一次, 同步作用到 vertices / points / normal."""
    angle_y = np.random.uniform(0, 2 * np.pi)

    R_y = np.array([
        [np.cos(angle_y),  0, np.sin(angle_y)],
        [0,                1, 0],
        [-np.sin(angle_y), 0, np.cos(angle_y)],
    ])

    rotated_vertices = np.dot(vertices, R_y.T)
    rotate_points = np.dot(points, R_y.T)
    rotate_normal = np.dot(normal, R_y.T)
    if return_matrix:
        return rotated_vertices, rotate_points, rotate_normal, R_y
    return rotated_vertices, rotate_points, rotate_normal


# ============================================================
# Ring 邻接构建
# ============================================================

def build_ring_adjacency(rings):
    """从 Ring 列表构建面邻接关系: 共享 >=2 顶点 (即共享一条边) 的两面互为邻居.

    Returns:
        adj: dict[face_idx, list[(neighbor_face_idx, shared_vertices_set)]]
    """
    edge_to_faces = {}
    for fi, ring in enumerate(rings):
        n = len(ring)
        for j in range(n):
            edge = tuple(sorted([ring[j], ring[(j + 1) % n]]))
            edge_to_faces.setdefault(edge, []).append(fi)

    adj = {fi: [] for fi in range(len(rings))}
    for _edge, face_list in edge_to_faces.items():
        if len(face_list) == 2:
            f1, f2 = face_list
            shared = set(rings[f1]) & set(rings[f2])
            adj[f1].append((f2, shared))
            adj[f2].append((f1, shared))
    return adj


# ============================================================
# Ring 顺序策略
# ============================================================

def _face_normals_and_centroids_y(rings, vertices):
    """计算每个面的单位法向 (Newell's method) 与质心 Y, 供建筑感知排序复用."""
    face_normals = []
    face_centroids_y = []
    for ring in rings:
        verts = vertices[ring]
        # Newell's method
        n = np.zeros(3)
        for j in range(len(verts)):
            v_c, v_n = verts[j], verts[(j + 1) % len(verts)]
            n[0] += (v_c[1] - v_n[1]) * (v_c[2] + v_n[2])
            n[1] += (v_c[2] - v_n[2]) * (v_c[0] + v_n[0])
            n[2] += (v_c[0] - v_n[0]) * (v_c[1] + v_n[1])
        norm = np.linalg.norm(n)
        if norm > 1e-10:
            n /= norm
        face_normals.append(n)
        face_centroids_y.append(verts[:, 1].mean())
    return np.array(face_normals), np.array(face_centroids_y)


def sort_rings_building_order_dfs(rings, vertices, adj, top_down=False):
    """[消融保留] 旧版建筑感知邻接 DFS 面遍历顺序.

    规则:
        1. 起始面 = 质心 Y 最低的面 (地基/底面); top_down=True 时改为最高面 (屋顶)
        2. 从起始面出发做邻接 DFS (栈)
        3. 邻居排序: 同法向量组优先 (一圈墙连续遍历完);
           同组内默认按质心高度升序 (自下而上), top_down=True 时降序 (自上而下)

    已知问题: queue.insert(0) 头插会把排好序的邻居整体翻转, 排在最后的高面 (屋顶)
    反而被优先弹出, 可能出现墙面尚未遍历完就跳到屋顶的情况. 仅作消融基线保留,
    默认请用 sort_rings_building_order (高度优先 best-first).
    """
    n_rings = len(rings)
    face_normals, face_centroids_y = _face_normals_and_centroids_y(rings, vertices)

    def normal_similarity(fi, fj):
        return abs(np.dot(face_normals[fi], face_normals[fj]))

    visited = [False] * n_rings
    ordered = []

    # 起点 / 续遍历起点 / 邻居高度排序方向 都按 top_down 翻转
    height_sign = -1.0 if top_down else 1.0

    start = int(np.argmax(face_centroids_y) if top_down else np.argmin(face_centroids_y))
    queue = [start]

    while queue or not all(visited):
        if not queue:
            remaining = [i for i in range(n_rings) if not visited[i]]
            if not remaining:
                break
            next_start = (max if top_down else min)(
                remaining, key=lambda i: face_centroids_y[i]
            )
            queue = [next_start]

        current = queue.pop(0)
        if visited[current]:
            continue
        visited[current] = True
        ordered.append(current)

        neighbors = [(nf, shared) for nf, shared in adj[current]
                     if not visited[nf]]
        neighbors.sort(key=lambda x: (
            -normal_similarity(current, x[0]),
            height_sign * face_centroids_y[x[0]],
        ))
        for nf, _ in neighbors:
            if not visited[nf]:
                queue.insert(0, nf)

    return ordered


def sort_rings_building_order(rings, vertices, adj, top_down=False):
    """建筑感知的面遍历顺序 (默认方法), 高度优先 best-first 前沿遍历.

    规则:
        1. 起始面 = 质心 Y 最低的面 (地基/底面); top_down=True 时改为最高面 (屋顶)
        2. best-first 前沿遍历: 每一步从「与已访问面相邻的未访问面」前沿中, 取质心
           Y 最低的面访问 (top_down=True 取最高). 这样只要墙比屋顶矮且连通, 所有
           墙面必然在屋顶之前遍历完, 不会出现墙没走完就跳到屋顶的情况.
        3. 同高度并列时, 优先选「与引入它的已访问邻居法向最接近」的面 (同朝向的墙
           成圈连续), 再用面索引兜底保证确定性.

    与旧版 sort_rings_building_order_dfs 的区别: 旧版是邻接 DFS, 且头插会把排好序的
    邻居整体翻转导致屋顶被提前遍历; 这里改为全局高度优先, 从根本上保证逐层推进.
    """
    n_rings = len(rings)
    face_normals, face_centroids_y = _face_normals_and_centroids_y(rings, vertices)

    def normal_similarity(fi, fj):
        return abs(float(np.dot(face_normals[fi], face_normals[fj])))

    # 起点方向 / 邻居高度排序方向都按 top_down 翻转: 乘 height_sign 后一律取「最小」
    height_sign = -1.0 if top_down else 1.0

    visited = [False] * n_rings
    ordered = []
    # frontier[fi] = 引入前沿面 fi 的已访问邻居中, 法向相似度最高的那个 (None = 分量种子)
    frontier = {}

    def best_sim(fi):
        parent = frontier.get(fi)
        return normal_similarity(parent, fi) if parent is not None else -1.0

    def frontier_key(fi):
        # 先按高度 (自下而上), 再按与连接面的同朝向程度, 最后按索引兜底
        return (height_sign * face_centroids_y[fi], -best_sim(fi), fi)

    while len(ordered) < n_rings:
        if not frontier:
            remaining = [i for i in range(n_rings) if not visited[i]]
            if not remaining:
                break
            # 新连通分量: 取 (最低/最高) 面作为种子, 与整体起点规则一致
            seed = min(remaining, key=lambda i: height_sign * face_centroids_y[i])
            frontier[seed] = None

        current = min(frontier, key=frontier_key)
        del frontier[current]
        if visited[current]:
            continue
        visited[current] = True
        ordered.append(current)

        for nf, _shared in adj[current]:
            if visited[nf]:
                continue
            # 同朝向的连接面胜出: 仅当 current 比已记录的 parent 更接近时才更新
            if nf not in frontier or normal_similarity(current, nf) > best_sim(nf):
                frontier[nf] = current

    return ordered


def sort_rings_face_order(rings):
    """消融基线: 按 ring 在输入列表中的索引顺序 (实际即 sort_vertices_and_rings 后的质心 Y 升序顺序)."""
    return list(range(len(rings)))


def sort_rings_random(rings, rng=None):
    """消融基线: 随机打乱 ring 顺序."""
    if rng is None:
        return np.random.permutation(len(rings)).tolist()
    return rng.permutation(len(rings)).tolist()


def sort_rings_nearest(rings, vertices):
    """消融基线: 贪心最近邻 (按面质心欧氏距离). 起点取质心 Y 最低面, 与建筑感知一致."""
    n = len(rings)
    if n == 0:
        return []
    centroids = np.stack(
        [vertices[np.asarray(r)].mean(axis=0) for r in rings], axis=0
    )
    visited = np.zeros(n, dtype=bool)
    start = int(np.argmin(centroids[:, 1]))
    ordered = [start]
    visited[start] = True
    for _ in range(n - 1):
        cur = centroids[ordered[-1]]
        d = np.linalg.norm(centroids - cur, axis=1)
        d[visited] = np.inf
        nxt = int(np.argmin(d))
        ordered.append(nxt)
        visited[nxt] = True
    return ordered


def compute_ring_order(method, rings, vertices, adj):
    """Ring 顺序策略统一入口, 用于消融实验.

    method ∈ {"building", "building_topdown", "building_dfs", "building_dfs_topdown",
              "face", "random", "nearest"}:
        building              : 默认, 高度优先 best-first 前沿遍历 (自下而上)
        building_topdown      : best-first 自上而下变体
        building_dfs          : [消融保留] 旧版邻接 DFS (自下而上)
        building_dfs_topdown  : 旧版 DFS 自上而下变体
        face / random / nearest: 其余消融基线
    """
    rings_arr = [np.array(r) for r in rings]
    if method == "building":
        return sort_rings_building_order(rings_arr, vertices, adj, top_down=False)
    if method == "building_topdown":
        return sort_rings_building_order(rings_arr, vertices, adj, top_down=True)
    if method == "building_dfs":
        return sort_rings_building_order_dfs(rings_arr, vertices, adj, top_down=False)
    if method == "building_dfs_topdown":
        return sort_rings_building_order_dfs(rings_arr, vertices, adj, top_down=True)
    if method == "face":
        return sort_rings_face_order(rings)
    if method == "random":
        return sort_rings_random(rings)
    if method == "nearest":
        return sort_rings_nearest(rings, vertices)
    raise ValueError(f"unknown ring_order method: {method!r}")


# ============================================================
# 顶点 / 环 量化-去重-排序规范化
# ============================================================

def sort_vertices_and_rings(vertices_, rings, num_tokens, canonicalize_ring, uid=None):
    """量化顶点 / 合并去重 / 清洗 ring / 坐标排序 / 规范化方向 / 按 Y 升序排序.

    Args:
        vertices_: np.ndarray[N, 3], 范围 [-0.5, 0.5].
        rings: list[list[int]], 每个环的顶点索引序列.
        num_tokens: 量化分辨率.
        canonicalize_ring: 签名 (ring_indices, vertices) -> canonical_ring
            的可调用对象. 不同数据集 (e.g. building3d 用 2D 投影面积, 其他用 3D 法向)
            规范方向的方法不同, 因此以参数传入.
        uid: 调试用标识符.

    Returns:
        final_vertices: 排序且去重后的顶点, 范围 [-0.5, 0.5].
        final_rings: 对应新顶点索引的 rings, 起点方向已规范化, 且按 Y 升序排列.
        vertex_map: np.ndarray[N], vertex_map[i] 是原 vertices_[i] 在 final_vertices
            中的下标; 被合并 / 丢弃的点 vertex_map[i] = -1.
    """
    assert (vertices_ <= 0.5).all() and (vertices_ >= -0.5).all()

    num_original_vertices = len(vertices_)

    # 1. 量化与点合并
    v_scaled = (vertices_ + 0.5) * num_tokens
    v_scaled -= 0.5
    v_quantized = np.clip(np.round(v_scaled), 0, num_tokens - 1).astype(int)

    unique_v, inverse_indices = np.unique(v_quantized, axis=0, return_inverse=True)

    # 2. Ring 清洗与映射
    valid_rings_indices = []
    active_node_set = set()

    for ring in rings:
        mapped_ring = inverse_indices[ring]

        clean_ring = []
        if len(mapped_ring) > 0:
            clean_ring.append(mapped_ring[0])
            for i in range(1, len(mapped_ring)):
                if mapped_ring[i] != mapped_ring[i - 1]:
                    clean_ring.append(mapped_ring[i])

        if len(clean_ring) >= 3:
            valid_rings_indices.append(clean_ring)
            active_node_set.update(clean_ring)

    if not valid_rings_indices:
        print(f"Warning: 处理后无有效 Ring, uid: {uid}")
        return np.empty((0, 3)), [], np.full(num_original_vertices, -1, dtype=int)

    # 3. 剔除游离点
    final_node_indices_unsorted = sorted(list(active_node_set))
    temp_vertices = unique_v[final_node_indices_unsorted]

    node_remap = {old_id: new_id for new_id, old_id in enumerate(final_node_indices_unsorted)}
    temp_rings = [[node_remap[idx] for idx in ring] for ring in valid_rings_indices]

    # 4. 坐标排序 (ZYX)
    sort_inds = np.lexsort(temp_vertices.T)
    final_vertices = temp_vertices[sort_inds]

    # 5. 更新 Ring 索引
    map_arr = np.argsort(sort_inds)
    final_rings = [[map_arr[idx] for idx in ring] for ring in temp_rings]

    # 6. 原始点 -> final 的映射
    unique_to_final_map = np.full(len(unique_v), -1, dtype=int)
    for temp_idx, unique_idx in enumerate(final_node_indices_unsorted):
        final_idx = map_arr[temp_idx]
        unique_to_final_map[unique_idx] = final_idx
    vertex_map = unique_to_final_map[inverse_indices]

    # 7. 归一化输出
    final_vertices = final_vertices / num_tokens - 0.5

    # 8. 规范化每个 ring 的起点和方向
    final_rings = [canonicalize_ring(ring, final_vertices) for ring in final_rings]

    # 9. 按 ring 质心 Y 升序排列 (自下而上)
    ring_y_centers = [final_vertices[ring, 1].mean() for ring in final_rings]
    ring_order = np.argsort(ring_y_centers)
    final_rings = [final_rings[i] for i in ring_order]

    return final_vertices, final_rings, vertex_map
