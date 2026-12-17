import os
import time
import torch
import numpy as np
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from polybuilding.misc import SmoothedValue
from polybuilding.scoring_poly import evaluate_polygon

from plyfile import PlyData, PlyElement

# Metric keys produced by scoring_poly.evaluate_polygon (fixed order for gather safety)
_POLY_METRIC_KEYS = [
    "corner_precision", "corner_recall", "corner_f1", "aco",
    "edge_precision", "edge_recall", "edge_f1",
    "wed",
    "chamfer_distance", "chamfer_pred_to_gt", "chamfer_gt_to_pred",
    "hausdorff_distance", "hausdorff_95",
]

def dedupe_vertices(vertices, rings, eps=1e-5):
    """
    合并几何上重复（间距 < eps）的顶点，重映射 rings 索引，
    去掉环内连续重复点和退化环，最后移除未被引用的顶点。

    Args:
        vertices: np.ndarray [N, 3]
        rings: list of list[int]
    Returns:
        new_vertices: np.ndarray [M, 3]
        new_rings: list of list[int]
    """
    vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    if len(vertices) == 0 or len(rings) == 0:
        return vertices, list(rings)

    # 量化合并接近的顶点
    keys = np.round(vertices / max(eps, 1e-12)).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    new_count = int(inverse.max()) + 1
    merged = np.zeros((new_count, 3), dtype=np.float32)
    cnt = np.zeros(new_count, dtype=np.int64)
    for i, idx in enumerate(inverse):
        merged[idx] += vertices[i]
        cnt[idx] += 1
    merged = merged / np.maximum(cnt, 1)[:, None]

    # 重映射 rings 并去掉连续重复 / 退化环
    new_rings = []
    for ring in rings:
        mapped = [int(inverse[v]) for v in ring]
        cleaned = []
        for v in mapped:
            if not cleaned or cleaned[-1] != v:
                cleaned.append(v)
        while len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
            cleaned.pop()
        if len(cleaned) >= 3:
            new_rings.append(cleaned)

    # 移除未被引用的顶点
    used = sorted({v for r in new_rings for v in r})
    if not used:
        return np.empty((0, 3), dtype=np.float32), []
    remap = {old: new for new, old in enumerate(used)}
    return merged[used], [[remap[v] for v in r] for r in new_rings]

@torch.no_grad()
@torch.no_grad()
def evaluate_poly(
    args,
    curr_epoch,
    model,
    dataset_loader,
    accelerator,
    logger,
    curr_train_iter=-1,
    test_only = False,
):
    """
    评估并可视化生成结果。每个采样输出 4 类文件：
      - {prefix}_cond_{uid}.ply         : 条件点云
      - {prefix}_seq_{uid}.obj          : seq 输入解码出的多边形（GT 序列对应的多边形）
      - {prefix}_{suc|fail}_poly_{uid}.obj : 模型预测的多边形（输出前对顶点去重）
      - {prefix}_tokens_{uid}.txt       : GT sequence 与 Pred sequence 的可读文本
    """
    do_generate = False
    has_plane_prior_archive = getattr(dataset_loader.dataset, "has_plane_prior_archive", False)
    if has_plane_prior_archive:
        logger.info("Loaded plane priors for evaluation.")
    num_batches = len(dataset_loader)
    logger.info(f"Start evaluating on {num_batches} batches, data samples: {len(dataset_loader.dataset)}")
    time_delta = SmoothedValue(window_size=10)
    before_eval_time = time.time()
    model.eval()

    epoch_str = f"[{curr_epoch}/{args.max_epoch}]" if curr_epoch > 0 else ""
    sample_id = 0
    if curr_train_iter % args.generate_every_iteration == 0 or test_only:
        storage_dir = os.path.join(args.checkpoint_dir,  'visualization', f'iter_{curr_train_iter}')
        os.makedirs(storage_dir, exist_ok=True)
        if has_plane_prior_archive and accelerator.is_main_process:
            with open(os.path.join(storage_dir, "plane_prior_experiment.txt"), "w", encoding="utf-8") as marker:
                marker.write("Loaded plane priors for evaluation.\n")

    cur_rank = accelerator.process_index
    loss_gather = defaultdict(list)
    metric_gather = defaultdict(list)  # 累积每个样本的多边形评价指标
    # 延迟到循环结束后集中多线程评价：(token_save_path, success, pv, pr, sv, sr)
    pending_eval_tasks = []
    success_count = 0
    total_pred_count = 0
    iter_count = 0

    for curr_iter, batch_data_label in enumerate(dataset_loader):

        curr_time = time.time()
        if "vertices" in batch_data_label and args.data_n_max_lines == args.gen_n_max_lines:
            loss_outputs = model(batch_data_label)

            for key, value in loss_outputs.items():
                if 'loss' in key.lower():
                    gathered_value = accelerator.gather(value)
                    loss_gather["val_"+key].append(gathered_value.mean().item())
        if iter_count % args.generate_every_data == 0 and (curr_train_iter % args.generate_every_iteration == 0 or test_only):
            do_generate = True
            from polybuilding.utils import (
                SavePolyModel,
                TokenVocabV4,
                seq_readable,
                detokenize_rings_v4,
                fix_face_normals_outward,
            )

            # normalize=False: 让模型 detokenize 出的预测顶点保留为整数 token 坐标，
            # 与下面 step 2 的 GT 序列保持一致，便于按格点 eps=0.5 合并。
            recon_results, pred_raw_tokens = model(batch_data_label, is_eval=True, normalize=False)
            batch_size = len(recon_results)
            vocab = TokenVocabV4(num_tokens=args.n_discrete_size, max_ref=getattr(args, 'max_ref', 30))

            for batch_id in range(batch_size):
                if 'uid' in batch_data_label:
                    uid = batch_data_label['uid'][batch_id]
                else:
                    uid = ""
                prefix = f"{cur_rank}_{sample_id}"

                # GT / Pred token 序列（去掉 padding）
                gt_seq = [t for t in batch_data_label['sequence'][batch_id].cpu().tolist() if t != -1]
                pred_seq = [t for t in pred_raw_tokens[batch_id].cpu().tolist() if t != -1]

                # 这两组变量用于后续指标计算（默认空）
                seq_vertices_eval, seq_rings_eval = None, None
                pred_vertices_eval, pred_rings_eval = None, None
                success = False

                # 1) cond 点云
                try:
                    pcd = batch_data_label['pc_normal'][batch_id].cpu().numpy()[:, :3]
                    pcd = pcd / np.abs(pcd).max() * 0.50
                    vertex = np.array([tuple(point) for point in pcd], dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
                    el = PlyElement.describe(vertex, 'vertex')
                    PlyData([el], text=True).write(os.path.join(storage_dir, f'{prefix}_cond_{uid}.ply'))
                except Exception as e:
                    print("evaluate_poly write cond pcd error", e)

                # 2) seq 输入对应的多边形（解码 GT sequence，输出前去重顶点）
                # 注意：detokenize_rings_v4 会把整数坐标除以 num_tokens 并减 0.5
                # 归一化到 [-0.5, 0.5]，导致点距≈1/num_tokens，1e-5 的 eps 难以可靠合并。
                # 这里把坐标还原回整数 token 空间 [0, num_tokens]，以 eps=0.5 按格点合并。
                try:
                    seq_vertices, seq_rings = detokenize_rings_v4(gt_seq, vocab, normalize=False)
                    if len(seq_rings) > 0:
                        seq_rings = fix_face_normals_outward(seq_vertices, seq_rings)
                        seq_vertices, seq_rings = dedupe_vertices(
                            seq_vertices, seq_rings, eps=0.5
                        )
                        seq_polys_1indexed = [[idx + 1 for idx in ring] for ring in seq_rings]
                        SavePolyModel(seq_vertices, seq_polys_1indexed,
                                      os.path.join(storage_dir, f'{prefix}_seq_{uid}.obj'))
                        seq_vertices_eval, seq_rings_eval = seq_vertices, seq_rings
                except Exception as e:
                    print("evaluate_poly write seq poly error", e)

                # 3) 预测多边形（输出前去重顶点；坐标已是整数 token 空间）
                try:
                    pred_vertices, pred_rings = recon_results[batch_id]
                    success = len(pred_rings) > 0
                    prefix_tag = "suc" if success else "fail"

                    if success:
                        # 修正面法向量方向（训练 canonical 化导致的法线朝内问题）
                        pred_rings = fix_face_normals_outward(pred_vertices, pred_rings)
                        # 顶点去重（按整数格点合并；同时清掉环内连续重复点和退化环）
                        pred_vertices, pred_rings = dedupe_vertices(
                            pred_vertices, pred_rings, eps=0.5
                        )
                        pred_vertices_eval, pred_rings_eval = pred_vertices, pred_rings

                    pred_polys_1indexed = [[idx + 1 for idx in ring] for ring in pred_rings]
                    SavePolyModel(pred_vertices, pred_polys_1indexed,
                                  os.path.join(storage_dir, f'{prefix}_{prefix_tag}_poly_{uid}.obj'))
                except Exception as e:
                    print("evaluate_poly write pred poly error", e)

                total_pred_count += 1
                if success:
                    success_count += 1

                # 4) GT / Pred token 序列文本
                token_save_path = os.path.join(storage_dir, f'{prefix}_tokens_{uid}.txt')
                try:
                    with open(token_save_path, 'w') as f:
                        gt_readable = seq_readable(gt_seq, vocab)
                        f.write(f"=== GT sequence ({len(gt_seq)} tokens) ===\n")
                        f.write(' '.join(gt_readable) + '\n\n')

                        pred_readable = seq_readable(pred_seq, vocab)
                        f.write(f"=== Pred sequence ({len(pred_seq)} tokens) ===\n")
                        f.write(' '.join(pred_readable) + '\n')
                except Exception as e:
                    print("evaluate_poly write tokens error", e)

                # 5) 延迟多边形评价指标（pred vs seq-decoded GT）：只收集任务，
                # 循环结束后用线程池并行计算，避免拖慢推理节拍。
                pending_eval_tasks.append((
                    token_save_path, success,
                    pred_vertices_eval, pred_rings_eval,
                    seq_vertices_eval, seq_rings_eval,
                ))

                sample_id += 1
        iter_count += 1
        time_delta.update(time.time() - curr_time)

        mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        logger.info(
            f"Evaluate {epoch_str}; Batch [{curr_iter}/{num_batches}]; " +
            f"Evaluating on iter: {curr_train_iter}; "
            f"Iter time {time_delta.avg:0.2f}; Mem {mem_mb:0.2f}MB"
        )
    loss_avg = {
        key: torch.tensor(loss_list, dtype=torch.float32).mean().item() \
            for key, loss_list in loss_gather.items()
    }

    # ===== 循环结束后集中多线程评价（scipy/numpy 释放 GIL，线程即可加速） =====
    def _compute_sample_metrics(task):
        idx, pv, pr, sv, sr = task
        try:
            metrics = evaluate_polygon(
                np.asarray(pv, dtype=np.float64),
                [list(r) for r in pr],
                np.asarray(sv, dtype=np.float64),
                [list(r) for r in sr],
                corner_thresh=5.0,
                num_samples=5000,
            )
            return idx, metrics, None
        except Exception as exc:
            return idx, None, exc

    per_sample_metrics = [None] * len(pending_eval_tasks)
    eval_tasks = []
    for i, (_, _, pv, pr, sv, sr) in enumerate(pending_eval_tasks):
        if (pv is not None and pr is not None and sv is not None and sr is not None
                and len(pr) > 0 and len(sr) > 0):
            eval_tasks.append((i, pv, pr, sv, sr))

    if eval_tasks:
        max_workers = min(len(eval_tasks), (os.cpu_count() or 4), 8)
        metrics_t0 = time.time()
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for idx, metrics, err in executor.map(_compute_sample_metrics, eval_tasks):
                if err is not None:
                    print("evaluate_poly compute metrics error", err)
                    continue
                per_sample_metrics[idx] = metrics
                for k in _POLY_METRIC_KEYS:
                    if k in metrics and np.isfinite(metrics[k]):
                        metric_gather[k].append(float(metrics[k]))
        logger.info(
            f"Parallel polygon metrics: {len(eval_tasks)} samples in "
            f"{time.time() - metrics_t0:.2f}s using {max_workers} threads"
        )

    # 将每个样本的指标追加到已写好的 token 文件
    for i, (token_save_path, success, _, _, _, _) in enumerate(pending_eval_tasks):
        sample_metrics = per_sample_metrics[i]
        try:
            with open(token_save_path, 'a') as f:
                f.write("\n=== Polygon Metrics (pred vs seq-decoded GT) ===\n")
                if sample_metrics is None:
                    reason = "prediction failed (empty rings)" if not success else "missing GT/Pred mesh"
                    f.write(f"  (skipped: {reason})\n")
                else:
                    for k in _POLY_METRIC_KEYS:
                        if k in sample_metrics:
                            f.write(f"  {k}: {sample_metrics[k]:.6f}\n")
        except Exception as e:
            print("evaluate_poly write metrics error", e)

    # ===== 聚合多边形评价指标，跨进程 gather =====
    device = accelerator.device
    metric_avg = {}
    for k in _POLY_METRIC_KEYS:
        values = metric_gather.get(k, [])
        local_sum = torch.tensor(
            [sum(values), float(len(values))], dtype=torch.float32, device=device
        )
        gathered = accelerator.gather(local_sum.unsqueeze(0))  # (world_size, 2)
        total_sum = gathered[:, 0].sum().item()
        total_cnt = gathered[:, 1].sum().item()
        if total_cnt > 0:
            metric_avg["val_metric_" + k] = total_sum / total_cnt

    # 成功率
    succ_local = torch.tensor(
        [float(success_count), float(total_pred_count)], dtype=torch.float32, device=device
    )
    succ_gathered = accelerator.gather(succ_local.unsqueeze(0))
    total_succ = succ_gathered[:, 0].sum().item()
    total_all = succ_gathered[:, 1].sum().item()
    if total_all > 0:
        metric_avg["val_metric_success_ratio"] = total_succ / total_all

    loss_avg.update(metric_avg)

    # ===== 在主进程打印总体指标到日志 =====
    if accelerator.is_main_process and metric_avg:
        logger.info("=" * 60)
        logger.info(f"Overall Polygon Metrics @ iter {curr_train_iter} "
                    f"(matched samples: {int(total_all)}, success: {int(total_succ)})")
        logger.info("-" * 60)
        for k, v in metric_avg.items():
            logger.info(f"  {k}: {v:.6f}")
        logger.info("=" * 60)

    if has_plane_prior_archive:
        loss_avg = {f"plane_prior/{key}": value for key, value in loss_avg.items()}
    return {}, loss_avg

