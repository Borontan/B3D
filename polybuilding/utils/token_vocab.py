"""
Token 词汇表与序列编解码工具。

包含:
  - TokenVocabV4:         v4 自回归词汇表（坐标 / FACE / ADJ / SEP / REF）
  - tokenize_rings_v4:    rings → token 序列（FACE/ADJ/SEP + REF 位置索引）
  - detokenize_rings_v4:  token 序列 → (vertices, rings)
  - tokenize:             v1 贪心 line-strip 序列化（基于 networkx 图遍历）
  - tokenize_rings:       v1 rings 序列化（SEP=num_tokens 分隔）
  - detokenize:           v1 序列 → (vertices, lines)，separator = num_tokens
  - detoken_ring:         v1 序列 → (vertices, rings)，separator = num_tokens
  - seq_readable:         调试用的可读化序列展示
"""

import numpy as np
import networkx as nx


class TokenVocabV4:
    """
    V4 词汇表，token ID 与模型内部 ID 完全一致，无需 +3 偏移。

    布局:
        0:   BOS
        1:   EOS
        2:   PAD
        3 ~ num_tokens+2:   坐标 token（坐标值 v → token ID v + 3）
        num_tokens+3:        FACE
        num_tokens+4:        ADJ
        num_tokens+5:        SEP
        num_tokens+6 ~ ...:  REF_0, REF_1, ...
    """
    def __init__(self, num_tokens=256, max_ref=30):
        self.num_tokens = num_tokens
        self.max_ref = max_ref

        # 模型级别特殊 token（与 pad_id_and_attn 中 bos/eos/pad 一致）
        self.BOS  = 0
        self.EOS  = 1
        self.PAD  = 2

        # 坐标 token: 坐标值 v → token ID v + COORD_OFFSET
        self.COORD_OFFSET = 3

        # 结构 token
        self.FACE = num_tokens + 3       # 259
        self.ADJ  = num_tokens + 4       # 260
        self.SEP  = num_tokens + 5       # 261

        # REF token: REF_0 = num_tokens + 6, ..., REF_29 = num_tokens + 35
        self.REF_BASE = num_tokens + 6   # 262

        self.vocab_size = self.REF_BASE + max_ref  # 292

    def coord_token(self, value):
        """坐标值(0~num_tokens-1) → token ID"""
        return value + self.COORD_OFFSET

    def coord_value(self, token):
        """token ID → 坐标值(0~num_tokens-1)"""
        return token - self.COORD_OFFSET

    def is_coord(self, t):
        """判断是否为坐标 token"""
        return self.COORD_OFFSET <= t < self.COORD_OFFSET + self.num_tokens

    def ref_token(self, position):
        """引用上一个面的第position个顶点"""
        assert 0 <= position < self.max_ref, f"REF position {position} out of range [0, {self.max_ref})"
        return self.REF_BASE + position

    def is_ref(self, t):
        return self.REF_BASE <= t < self.REF_BASE + self.max_ref

    def ref_position(self, t):
        """从REF token解析出引用的位置"""
        return t - self.REF_BASE

    def is_special(self, t):
        """判断是否为非坐标 token（BOS/EOS/PAD/FACE/ADJ/SEP/REF 等）"""
        return not self.is_coord(t)

    def name(self, t):
        if t == self.BOS: return "BOS"
        if t == self.EOS: return "EOS"
        if t == self.PAD: return "PAD"
        if t == self.FACE: return "FACE"
        if t == self.ADJ: return "ADJ"
        if t == self.SEP: return "SEP"
        if self.is_ref(t): return f"REF_{self.ref_position(t)}"
        if self.is_coord(t): return str(self.coord_value(t))
        return f"UNK_{t}"


def tokenize_rings_v4(vertices_, rings, vocab, ring_order, use_ref=True, ref_overflow_fallback=False):
    """Ring 序列化 v4: REF 带位置索引.

    序列示例:
        [FACE] v₀ v₁ v₂ v₃ v₄   [ADJ] REF_3 REF_4 v₅ v₆   [SEP] [FACE] v₇ v₈ v₉

    REF_i 表示引用上一个面（按输出顺序）的第 i 个顶点.

    消融:
        use_ref=False 时所有共享顶点也按坐标输出 (FACE/ADJ/SEP 标记仍保留,
        解码端通过坐标去重恢复共享关系).

    Args:
        ref_overflow_fallback: 默认 False, 当 REF 位置 >= vocab.max_ref 时直接 assert 崩掉;
            设为 True 时超限的共享顶点自动降级为坐标存储 (解码端通过 v_map 去重仍能恢复共享关系).
    """
    dis_vertices = np.clip(
        np.round((vertices_ + 0.5) * vocab.num_tokens), 0, vocab.num_tokens - 1
    ).astype(int)

    sequence = []
    id_sequence = []

    prev_ring_verts = []   # 上一个面的顶点列表（按输出顺序）
    prev_ring_set = set()
    is_first = True

    for ring_idx in ring_order:
        ring = rings[ring_idx]
        current_set = set(ring)
        shared = current_set & prev_ring_set
        is_adjacent = len(shared) >= 2 and not is_first

        # ---- 面起始标记 ----
        if is_adjacent:
            sequence.append(vocab.ADJ)
            id_sequence.append(1)
        else:
            if not is_first:
                sequence.append(vocab.SEP)
                id_sequence.append(3)
            sequence.append(vocab.FACE)
            id_sequence.append(1)

        # ---- 构建 prev 顶点 → 位置 的映射 ----
        prev_v_to_pos = {}
        if is_adjacent:
            for pos, v in enumerate(prev_ring_verts):
                if v not in prev_v_to_pos:  # 取第一次出现的位置
                    prev_v_to_pos[v] = pos

        # ---- 按 Ring 原始顺序输出每个顶点 ----
        output_verts = []
        for v_idx in ring:
            can_ref = (
                use_ref and is_adjacent and v_idx in shared and v_idx in prev_v_to_pos
            )
            if can_ref and ref_overflow_fallback and prev_v_to_pos[v_idx] >= vocab.max_ref:
                can_ref = False
            if can_ref:
                pos = prev_v_to_pos[v_idx]
                sequence.append(vocab.ref_token(pos))
                id_sequence.append(2)
            else:
                x, y, z = dis_vertices[v_idx].tolist()
                sequence.extend([
                    vocab.coord_token(x),
                    vocab.coord_token(y),
                    vocab.coord_token(z),
                ])
                id_sequence.extend([7, 8, 9])
            output_verts.append(v_idx)

        prev_ring_verts = output_verts
        prev_ring_set = current_set
        is_first = False

    # 不再手动追加 EOS，由 pad_id_and_attn 统一管理 BOS/EOS/PAD
    return sequence, id_sequence


def detokenize_rings_v4(sequence, vocab, normalize=True):
    """v4 序列反序列化为 (vertices, rings).

    REF_i → 取 prev_ring[i] 的顶点索引 (简单、无歧义、不依赖排列约定).
    坐标 token 需要减去 vocab.COORD_OFFSET 还原为坐标值.
    """
    seq = [t for t in sequence if t != vocab.PAD]

    vertices_list = []
    v_map = {}
    all_rings = []

    current_ring = []
    prev_ring_vertices = []

    def save_ring():
        nonlocal current_ring, prev_ring_vertices
        if len(current_ring) >= 3:
            all_rings.append(list(current_ring))
            prev_ring_vertices = list(current_ring)
        current_ring = []

    i = 0
    while i < len(seq):
        t = seq[i]

        if t == vocab.EOS:
            save_ring()
            break

        if t == vocab.SEP:
            save_ring()
            i += 1
            continue

        if t == vocab.FACE or t == vocab.ADJ:
            save_ring()
            i += 1
            continue

        if vocab.is_ref(t):
            pos = vocab.ref_position(t)
            if pos < len(prev_ring_vertices):
                current_ring.append(prev_ring_vertices[pos])
            i += 1
            continue

        if (i + 2 < len(seq)
                and vocab.is_coord(seq[i])
                and vocab.is_coord(seq[i + 1])
                and vocab.is_coord(seq[i + 2])):
            x = vocab.coord_value(seq[i])
            y = vocab.coord_value(seq[i + 1])
            z = vocab.coord_value(seq[i + 2])
            v_tuple = (x, y, z)
            if v_tuple not in v_map:
                v_map[v_tuple] = len(vertices_list)
                vertices_list.append(v_tuple)
            current_ring.append(v_map[v_tuple])
            i += 3
        else:
            i += 1
    else:
        save_ring()

    if not vertices_list:
        return np.empty((0, 3)), []

    vertices = np.array(vertices_list, dtype=np.float32)
    if normalize:
        vertices = vertices / vocab.num_tokens - 0.5
    return vertices, all_rings


def tokenize(vertices_, lines_, num_tokens):
    """v1 line-strip 序列化: 贪心 DFS 生成 line-strip, 死胡同插入 SEP.

    Args:
        vertices_: np.ndarray[N, 3], 范围 [-0.5, 0.5].
        lines_:    np.ndarray[E, 2], 顶点索引.
        num_tokens: 量化分辨率; separator token = num_tokens, pad = -1.

    Returns:
        final_sequence: list[int], 由坐标 token 和 separator 构成.
        id_sequence:    list[int], 对应的语义 ID 流.
    """
    graph = nx.Graph()
    graph.add_edges_from(lines_)

    unvisited_edges = set()
    for u, v in lines_:
        unvisited_edges.add(tuple(sorted((u, v))))
    dis_vertices = np.asarray((vertices_ + 0.5) * num_tokens)

    sorted_lines_pool = [tuple(l) for l in lines_]
    pool_idx = 0

    sequence = []
    while len(unvisited_edges) > 0:
        # Case A: 开始新序列 (Start new strip)
        if len(sequence) == 0 or sequence[-1] == -1:
            start_edge = None
            while pool_idx < len(sorted_lines_pool):
                e = sorted_lines_pool[pool_idx]
                if e in unvisited_edges:
                    start_edge = e
                    break
                pool_idx += 1

            if start_edge is None:
                break

            u, v = start_edge
            sequence.extend([u, v])
            unvisited_edges.remove(start_edge)

        # Case B: 延续序列 (Continue strip)
        else:
            cur_vertex = sequence[-1]
            neighbors = sorted(list(graph.neighbors(cur_vertex)))

            next_token = None
            for neighbor in neighbors:
                edge_key = tuple(sorted((cur_vertex, neighbor)))
                if edge_key in unvisited_edges:
                    next_token = neighbor
                    unvisited_edges.remove(edge_key)
                    break  # Greedy: 找到第一条可行的路就走

            if next_token is not None:
                sequence.append(next_token)
            else:
                sequence.append(-1)  # 死胡同，插入分隔符

    final_sequence = []
    id_sequence = []

    split_flag = 2

    for token_id in sequence:
        if token_id == -1:
            final_sequence.append(num_tokens)
            id_sequence.append(3)
            split_flag = 2
        else:
            final_sequence.extend(dis_vertices[token_id].tolist())
            if split_flag == 0:
                id_sequence.extend([7, 8, 9])
            else:
                split_flag -= 1
                id_sequence.extend([4, 5, 6])

    assert len(final_sequence) == len(id_sequence)

    return final_sequence, id_sequence


def tokenize_rings(vertices_, rings, num_tokens):
    """v1 rings 序列化: 每个环顶点序列展开, 以 SEP=num_tokens 分隔.

    Args:
        vertices_: np.ndarray[N, 3], 范围 [-0.5, 0.5].
        rings:     list[list[int]], 每个环的顶点索引序列.
        num_tokens: 量化分辨率; separator token = num_tokens.

    Returns:
        final_sequence: list[int].
        id_sequence:    list[int].
    """
    dis_vertices = np.asarray((vertices_ + 0.5) * num_tokens)

    sequence = []
    for i in range(len(rings)):
        r = rings[i]
        if len(r) < 3:
            continue
        sequence.extend(r)
        if i != len(rings) - 1:
            sequence.append(-1)

    final_sequence = []
    id_sequence = []

    split_flag = 3
    for token_id in sequence:
        if token_id == -1:
            final_sequence.append(num_tokens)
            id_sequence.append(3)
            split_flag = 3
        else:
            coords = dis_vertices[token_id].astype(int).tolist()
            final_sequence.extend(coords)
            if split_flag == 0:
                id_sequence.extend([7, 8, 9])
            else:
                split_flag -= 1
                id_sequence.extend([4, 5, 6])

    assert len(final_sequence) == len(id_sequence)

    return final_sequence, id_sequence


def detokenize(sequence, num_tokens=128):
    """v1 序列反序列化为 (vertices, lines).

    Args:
        sequence: 一维数组, 包含坐标 token 和分隔符 (padding = -1).
        num_tokens: 量化分辨率; separator token = num_tokens.

    Returns:
        vertices (np.ndarray[float32, (V, 3)]): 坐标, 范围 [-0.5, 0.5].
        lines (np.ndarray[int32, (E, 2)]): 基于 vertices 的边索引.
    """
    sequence = np.array(sequence, dtype=int)
    valid_mask = sequence != -1
    seq = sequence[valid_mask]

    separator_token = num_tokens

    vertices_list = []
    lines_list = []
    v_map = {}

    i = 0
    current_strip_indices = []

    while i < len(seq):
        token = seq[i]

        if token == separator_token:
            current_strip_indices = []
            i += 1
            continue

        if i + 2 >= len(seq):
            break

        x_tok, y_tok, z_tok = seq[i], seq[i + 1], seq[i + 2]
        v_tuple = (x_tok, y_tok, z_tok)

        if v_tuple not in v_map:
            v_map[v_tuple] = len(vertices_list)
            vertices_list.append(v_tuple)

        curr_v_idx = v_map[v_tuple]

        if len(current_strip_indices) > 0:
            prev_v_idx = current_strip_indices[-1]
            if prev_v_idx != curr_v_idx:
                lines_list.append([prev_v_idx, curr_v_idx])

        current_strip_indices.append(curr_v_idx)
        i += 3

    if len(vertices_list) == 0:
        return np.empty((0, 3)), np.empty((0, 2))

    vertices = np.array(vertices_list, dtype=np.float32)
    vertices = vertices / num_tokens - 0.5

    lines = np.array(lines_list, dtype=np.int32)

    return vertices, lines


def detoken_ring(sequence, num_tokens=128):
    """v1 序列反序列化为 (vertices, rings) — 闭合多边形.

    Args:
        sequence: 一维数组, 包含坐标 token 和分隔符.
        num_tokens: 量化分辨率; separator token = num_tokens.

    Returns:
        vertices (np.ndarray[float32, (V, 3)]): 坐标, 范围 [-0.5, 0.5].
        rings (list[np.ndarray[int32]]): 每个元素为一个环的顶点索引, 隐式闭合.
    """
    sequence = np.array(sequence, dtype=int)
    valid_mask = sequence != -1
    seq = sequence[valid_mask]

    separator_token = num_tokens

    vertices_list = []
    v_map = {}
    rings = []

    sep_positions = np.where(seq == separator_token)[0]
    segment_starts = [0] + (sep_positions + 1).tolist()
    segment_ends = sep_positions.tolist() + [len(seq)]

    for start, end in zip(segment_starts, segment_ends):
        segment = seq[start:end]
        if len(segment) == 0:
            continue

        n_verts = len(segment) // 3
        if n_verts < 3:
            continue

        ring_indices = []
        for j in range(n_verts):
            x_tok = int(segment[j * 3])
            y_tok = int(segment[j * 3 + 1])
            z_tok = int(segment[j * 3 + 2])
            v_tuple = (x_tok, y_tok, z_tok)
            if v_tuple not in v_map:
                v_map[v_tuple] = len(vertices_list)
                vertices_list.append(v_tuple)
            ring_indices.append(v_map[v_tuple])

        rings.append(np.array(ring_indices, dtype=np.int32))

    if len(vertices_list) == 0:
        return np.empty((0, 3)), []

    vertices = np.array(vertices_list, dtype=np.float32)
    vertices = vertices / num_tokens - 0.5

    return vertices, rings


def seq_readable(seq, vocab):
    """将token序列转为可读字符串列表，用于调试可视化"""
    readable = []
    j = 0
    while j < len(seq):
        t = seq[j]
        if vocab.is_special(t):
            readable.append(f"[{vocab.name(t)}]")
            j += 1
        else:
            # 坐标 token，每3个一组显示实际坐标值
            if j + 2 < len(seq) and vocab.is_coord(seq[j+1]) and vocab.is_coord(seq[j+2]):
                readable.append(f"({vocab.coord_value(seq[j])},{vocab.coord_value(seq[j+1])},{vocab.coord_value(seq[j+2])})")
                j += 3
            else:
                readable.append(str(vocab.coord_value(t)))
                j += 1
    return readable
