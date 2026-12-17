"""Calgary polygon samples, geometric augmentation, and ring tokenization."""
import os

import numpy as np
import tqdm

from polybuilding.utils import (
    TokenVocabV4,
    rings_to_lines,
    tokenize_rings_v4,
)
from polybuilding.dataset.ring_utils import (
    rotate_,
    build_ring_adjacency,
    compute_ring_order,
    sort_vertices_and_rings,
)
from polybuilding.dataset.plane_priors import encode_plane_prior, load_samples, split_paths


class BasePolygonDataset:
    # ----- 子类可覆盖的配置 -----
    eval_func = None              # 必须由子类设置
    max_vertices_factor = 2       # max_vertices = max_lines * factor * max_ratio
    min_faces = 6                 # 面数 < 此值的样本被跳过

    def __init__(self, args, split_set="train"):
        super().__init__()
        self.num_tokens = args.n_discrete_size
        self.no_aug = args.no_aug
        self.max_seq_ratio = args.max_seq_ratio
        self.split_set = split_set
        if split_set == "test":
            self.no_aug = True
        self.shift_scale = args.shift_scale

        # ring 编码 REF token 受限：单面顶点数超过此值的样本会被丢弃
        self.max_face_vertices = getattr(args, 'max_face_vertices', 30)
        # TokenVocabV4 的 REF token 数量上限，应 >= max_face_vertices
        self.max_ref = getattr(args, 'max_ref', 30)

        self.max_lines = args.data_n_max_lines
        self.max_ratio = 0.70
        self.max_vertices = int(self.max_lines * self.max_vertices_factor * self.max_ratio)

        self.min_lines = args.n_min_lines
        self.min_ratio = 0.40

        # 与 model (single_gpt_ring_v2.py) 的位置编码上限严格对齐：
        #   model.max_length = n_max_lines * 6 * max_seq_ratio + 3 + cond_length
        #   cond_length 由 model 自己拼接, BOS/EOS 由 pad_id_and_attn 添加
        # 所以 dataset 输出的「内容 token」上限 = n_max_lines * 6 * max_seq_ratio + 1
        self.line_per_token = 6
        self.max_token_length = int(args.n_max_lines * self.line_per_token * args.max_seq_ratio) + 1

        self.num_plane_queries = args.num_plane_queries
        self.data = self._load_data(args)

    def _load_data(self, args):
        """默认加载策略：兼容单文件 {split}.npz / 分块 {split}_*.npz，
        且兼容两种 sample 字段命名 (buildingworld 'data' + 'vert/face/pts'
        与旧版 'npz_list' + 'vertices/order/points_normal').
        bayern_256_v2 等只使用单文件 + 单格式的子类应覆盖此方法。
        """
        chunk_paths = split_paths(args.data_dir, self.split_set)

        data = []
        stats = {'face': 0, 'seq': 0}
        chunk_iter = tqdm.tqdm(chunk_paths, desc=f"加载 {self.split_set} 分块",
                               unit="chunk", dynamic_ncols=True)
        for cp in chunk_iter:
            samples = load_samples(cp)
            for s in tqdm.tqdm(samples, desc=os.path.basename(cp),
                               leave=False, dynamic_ncols=True):
                sample = self._convert_sample(s, stats)
                if sample is not None:
                    data.append(sample)
            chunk_iter.set_postfix(kept=len(data),
                                   skip_face=stats['face'],
                                   skip_seq=stats['seq'])
            del samples

        print(f"{self.split_set} dataset total samples: {len(data)} "
              f"(chunks={len(chunk_paths)}, "
              f"因单面顶点数>{self.max_face_vertices} 跳过 {stats['face']} 个, "
              f"因序列长度上界>{self.max_token_length} 跳过 {stats['seq']} 个)")
        return data

    def _convert_sample(self, s, stats):
        """统一字段命名 + 长度过滤; 不通过则返回 None, 顺带累加 stats。"""
        faces = s['face'] if 'face' in s else s.get('order')
        if faces is None or len(faces) < self.min_faces:
            return None
        if max(len(fc) for fc in faces) > self.max_face_vertices:
            stats['face'] += 1
            return None
        # 预估 tokenize_rings_v4 输出的「内容 token」上界（不含 BOS/EOS, 由 model 拼接）：
        #   每个面：FACE/ADJ + 可能的 SEP ≈ 2 个 marker token
        #   每个顶点：最坏情况无 REF dedup, 全部 3 个坐标 token
        n_faces = len(faces)
        total_ring_v = sum(len(fc) for fc in faces)
        seq_upper = 2 * n_faces + 3 * total_ring_v
        if seq_upper > self.max_token_length:
            stats['seq'] += 1
            return None

        # 统一字段名: 把 buildingworld 的 vert/face/pts 改为旧名
        # vertices/order/points_normal, normal 保持独立, 并统一为 0-indexed
        if 'vert' in s:
            vertices = np.asarray(s['vert'], dtype=np.float32)
            order = [list(map(int, fc)) for fc in s['face']]
            points_normal = np.asarray(s['pts'], dtype=np.float32)
            normal = np.asarray(s['normal'], dtype=np.float32)
        else:
            vertices = np.asarray(s['vertices'], dtype=np.float32)
            order = [list(np.asarray(fc, dtype=int) - 1) for fc in s['order']]
            pn = np.asarray(s['points_normal'], dtype=np.float32)
            points_normal = pn[:, :3]
            normal = pn[:, 3:]

        sample = {
            'uid': s['uid'],
            'vertices': vertices,
            'order': order,
            'points_normal': points_normal,
            'normal': normal,
        }
        if 'l_num' in s:
            sample['l_num'] = int(s['l_num'])
        if 'category' in s:
            sample['category'] = s['category']
        return sample

    def __len__(self):
        return len(self.data)

    def sort_vertices_and_rings(self, vertices_, rings, uid=None):
        return sort_vertices_and_rings(
            vertices_, rings, self.num_tokens, self._canonicalize_ring, uid=uid
        )

    def _canonicalize_ring(self, ring_indices, vertices):
        """
        规范化单个 ring 的遍历起点和方向（Y 轴向上坐标系）：
        - 起点 = ZYX 字典序最小的顶点（Z 优先，再 Y，再 X）
        - 方向 = 主导轴上法向量分量为正
        """
        ring = np.array(ring_indices)
        coords = vertices[ring]

        # 找起点：Y（高度）优先，Z（前后）次，X（左右）末
        local_order = np.lexsort(coords[:, [0, 2, 1]].T)
        start = local_order[0]
        ring = np.roll(ring, -start)
        coords = np.roll(coords, -start, axis=0)

        # 计算 3D 有向面积法向量
        coords_next = np.roll(coords, -1, axis=0)
        cross_products = np.cross(coords, coords_next)
        normal = np.sum(cross_products, axis=0)

        # 找到法向量中绝对值最大的那一维索引并据此规范化方向
        dominant_axis = np.argmax(np.abs(normal))
        if normal[dominant_axis] < 0:
            ring = np.concatenate([ring[:1], ring[1:][::-1]])

        return ring.tolist()

    def __getitem__(self, idx):
        data = self.data[idx]

        # 加载阶段已统一字段名: vertices / order(0-indexed) / points_normal(=点云Nx3) / normal
        vertices = data['vertices']
        rings = data['order']
        points = data['points_normal']
        normal = data['normal']
        plane_prior = data.get('plane_prior')
        linear = np.eye(3)
        lines = rings_to_lines(rings)
        assert vertices.shape[1] == 3

        data_dict = {}
        if 'category' in data:
            data_dict['uid'] = data['category'] + '_' + data['uid']
        else:
            data_dict['uid'] = data['uid']

        # 缩放
        if not self.no_aug:
            x_lims = (0.75, 1.25)
            y_lims = (0.75, 1.25)
            z_lims = (0.75, 1.25)

            x = np.random.uniform(low=x_lims[0], high=x_lims[1], size=(1,))
            y = np.random.uniform(low=y_lims[0], high=y_lims[1], size=(1,))
            z = np.random.uniform(low=z_lims[0], high=z_lims[1], size=(1,))
            vertices = np.stack([vertices[:, 0] * x, vertices[:, 1] * y, vertices[:, 2] * z], axis=-1)
            points = np.stack([points[:, 0] * x, points[:, 1] * y, points[:, 2] * z], axis=-1)
            normal = np.stack([normal[:, 0] / x, normal[:, 1] / y, normal[:, 2] / z], axis=-1)
            normal = normal / (np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-8)
            linear = np.diag(np.concatenate([x, y, z]))

        # normalize x, y, z
        all_data = np.concatenate([vertices, points], axis=0)
        bounds = np.array([all_data.min(axis=0), all_data.max(axis=0)])
        center = (bounds[0] + bounds[1]) / 2
        vertices = vertices - center
        points = points - center
        translation = -center

        # 水平旋转
        if not self.no_aug:
            vertices, points, normal, rotation = rotate_(vertices, points, normal, return_matrix=True)
            linear = rotation @ linear
            translation = rotation @ translation

        # scale to -0.5 to 0.5
        all_data = np.concatenate([vertices, points], axis=0)
        bounds = np.array([all_data.min(axis=0), all_data.max(axis=0)])
        center = (bounds[0] + bounds[1]) / 2
        span = (bounds[1] - bounds[0]).max()
        vertices = (vertices - center) / span
        points = (points - center) / span
        linear /= span
        translation = (translation - center) / span

        if not self.no_aug:
            # 随机将物体缩小到 75% ~ 95%，这样盒子里就有空隙了
            global_scale = np.random.uniform(0.75, 0.95)
            vertices *= global_scale
            points *= global_scale
            linear *= global_scale
            translation *= global_scale

        # shift x, y, z
        if not self.no_aug:
            x_lims = (-self.shift_scale, self.shift_scale)
            y_lims = (-self.shift_scale, self.shift_scale)
            z_lims = (-self.shift_scale, self.shift_scale)
            x = np.random.uniform(low=x_lims[0], high=x_lims[1], size=(1,))
            y = np.random.uniform(low=y_lims[0], high=y_lims[1], size=(1,))
            z = np.random.uniform(low=z_lims[0], high=z_lims[1], size=(1,))
            all_data = np.concatenate([vertices, points], axis=0)
            x = max(min(x, 0.5 - all_data[:, 0].max()), -0.5 - all_data[:, 0].min())
            y = max(min(y, 0.5 - all_data[:, 1].max()), -0.5 - all_data[:, 1].min())
            z = max(min(z, 0.5 - all_data[:, 2].max()), -0.5 - all_data[:, 2].min())
            vertices = np.stack([vertices[:, 0] + x, vertices[:, 1] + y, vertices[:, 2] + z], axis=-1)
            points = np.stack([points[:, 0] + x, points[:, 1] + y, points[:, 2] + z], axis=-1)
            translation += [np.asarray(shift).item() for shift in (x, y, z)]

        vertices = vertices.clip(-0.5, 0.5)
        points = points.clip(-0.5, 0.5)
        assert vertices.min() >= -0.5 and vertices.max() <= 0.5

        gt_vertices, gt_lines = vertices.copy(), lines.copy()

        # 适用于Ring (rings/lines 均为 0-indexed)
        vertices, rings, vertex_map = self.sort_vertices_and_rings(vertices, rings, data_dict['uid'])
        if vertices is None:
            return self.__getitem__(np.random.randint(0, len(self.data)))

        vertex_map_arr = np.asarray(vertex_map, dtype=np.int32)
        lines = vertex_map_arr[lines]
        lines = lines[lines[:, 0] != lines[:, 1]]

        vocab = TokenVocabV4(self.num_tokens, max_ref=self.max_ref)
        adj = build_ring_adjacency(rings)
        ring_order = compute_ring_order("building", rings, vertices, adj)
        sequence, id_sequence = tokenize_rings_v4(
            vertices, rings, vocab, ring_order,
        )

        if sequence is None:
            print("tokenize failed, reroll!")
            return self.__getitem__(np.random.randint(0, len(self.data)))
        assert len(sequence) == len(id_sequence)

        pad_sequence = np.ones(self.max_token_length) * -1
        pad_sequence[:len(sequence)] = sequence

        pad_id_sequence = np.ones(self.max_token_length) * -1
        pad_id_sequence[:len(id_sequence)] = id_sequence

        pad_vertices = np.ones((self.max_vertices, 3)) * -1
        pad_lines = np.ones((self.max_lines, 2)) * -1

        num_vertices, num_lines = len(vertices), len(lines)
        pad_vertices[:num_vertices] = vertices
        pad_lines[:num_lines] = lines

        pad_gt_vertices = np.ones((self.max_vertices, 3)) * -1
        pad_gt_lines = np.ones((self.max_lines, 2)) * -1

        num_gt_vertices, num_gt_lines = len(gt_vertices), len(gt_lines)
        pad_gt_vertices[:num_gt_vertices] = gt_vertices
        pad_gt_lines[:num_gt_lines] = gt_lines

        data_dict['vertices'] = np.asarray(pad_vertices).astype(np.float16)
        data_dict['lines'] = np.asarray(pad_lines).astype(np.int64)
        data_dict['sequence'] = np.asarray(pad_sequence).astype(np.int64)
        data_dict['id_sequence'] = np.asarray(pad_id_sequence).astype(np.int64)
        data_dict['gt_v'] = np.asarray(pad_gt_vertices).astype(np.float16)
        data_dict['gt_l'] = np.asarray(pad_gt_lines).astype(np.int64)
        data_dict['pc_normal'] = np.concatenate([points, normal], axis=-1).astype(np.float16)

        data_dict["plane_prior"] = encode_plane_prior(
            plane_prior, self.num_plane_queries, linear, translation, num_points=len(points),
        )
        return data_dict
