import os
import datetime
import argparse
import logging

import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, set_seed

from polybuilding.engine import do_train
from polybuilding.dataset.calgary_256 import Dataset
from polybuilding.models.single_gpt_ring_v2_PAE import SingleGPT_PAE
from options import add_data_args, add_model_args


# ---------------------------------------------------------------------------
# argparse helpers
# ---------------------------------------------------------------------------
def make_parser():
    parser = argparse.ArgumentParser(description="Train PolyAnything on Calgary with optional plane priors.")
    add_data_args(parser)
    add_model_args(parser)
    parser.add_argument("--shapevae_checkpoint", help="Michelangelo shapevae-256.ckpt for fresh training")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--pretrained_weights", help="Warm start from a PolyAnything checkpoint")
    weights.add_argument("--resume", help="Resume from a training checkpoint with optimizer state")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--defrozen", action="store_true", help="Fine-tune the full point encoder")

    ##### 优化器 & 学习率 #####
    parser.add_argument("--base_lr", default=5e-5, type=float)
    parser.add_argument("--final_lr", default=7e-6, type=float)
    parser.add_argument("--warm_lr", default=1e-6, type=float)
    parser.add_argument("--warm_lr_epochs", default=1, type=int)
    parser.add_argument("--weight_decay", default=0.1, type=float)
    parser.add_argument("--clip_gradient", default=0.5, type=float, help="Max L2 norm of the gradient")
    parser.add_argument("--gradient_accumulation_steps", default=1, type=int)

    ##### 采样策略 #####
    parser.add_argument("--no_resample", default=False, action="store_true",
                        help="关闭 progressive-balanced resampling (默认启用)")
    parser.add_argument("--weight_mode", default="power", type=str, choices=["power", "exp"],
                        help="权重模式: power=(label+1)^gamma, exp=exp(gamma*label)")
    parser.add_argument("--gamma", default=1.5, type=float, help="复杂度加权倾斜度, 越大越倾向难样本")
    parser.add_argument("--line_delta", default=10, type=int, help="bin size for line count resampling")
    parser.add_argument("--warmup_epochs", default=60, type=int,
                        help="采样中心从简单样本转移到困难样本的epoch数")

    ##### 训练流程 #####
    parser.add_argument("--max_epoch", default=150, type=int)
    parser.add_argument("--start_epoch", default=-1, type=int)
    parser.add_argument("--batchsize_per_gpu", default=12, type=int)
    parser.add_argument("--precision", default="bf16", type=str)
    parser.add_argument("--seed", default=0, type=int)

    ##### 日志 & 保存 #####
    parser.add_argument("--checkpoint_dir", default="calgary_plane", type=str)
    parser.add_argument("--log_every", default=10, type=int)
    parser.add_argument("--save_every", default=10000, type=int)
    parser.add_argument("--eval_every_iteration", default=5000, type=int)
    parser.add_argument("--start_eval_after", default=10000, type=int)

    ##### 推理 & 测试 #####
    parser.add_argument("--test_only", default=False, action="store_true")
    parser.add_argument("--generate_every_iteration", default=50000, type=int)
    parser.add_argument("--generate_every_data", default=1, type=int)

    return parser


def setup_accelerator_and_logger(args):
    """建立 checkpoint_dir + Accelerator + 日志双写 (txt + console)。"""
    cur_time = datetime.datetime.now().strftime("%Y%m%d_%H-%M-%S")
    run_name = args.checkpoint_dir + "_" + cur_time
    args.checkpoint_dir = os.path.join("gpt_output", run_name)
    print("checkpoint_dir:", args.checkpoint_dir)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.precision,
        log_with="tensorboard",
        project_dir=args.checkpoint_dir,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )

    log_file_path = os.path.join(args.checkpoint_dir, f"train_rank{accelerator.process_index}.log")
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
    file_handler = logging.FileHandler(log_file_path)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    root_logger.addHandler(file_handler)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    root_logger.addHandler(console_handler)

    logger = get_logger(__file__)
    logger.info(f"Log file will be saved to: {log_file_path}")
    logger.info("========== Configuration ==========")
    for k, v in sorted(vars(args).items()):
        logger.info(f"  {k}: {v}")
    logger.info("===================================")

    return accelerator, logger


def build_dataloaders(args):
    train_dataset = Dataset(args, split_set="train")
    test_dataset = Dataset(args, split_set="test")

    if len(train_dataset) < args.batchsize_per_gpu or len(test_dataset) < args.batchsize_per_gpu:
        raise ValueError("Each split must have at least --batchsize_per_gpu usable samples")

    sampler = None
    if not args.no_resample:
        from polybuilding.utils import ProgressivelyBalancedSampler
        sampler = ProgressivelyBalancedSampler(
            train_dataset,
            line_delta=args.line_delta,
            epochs=args.max_epoch,
            warmup_epochs=args.warmup_epochs,
            gamma=args.gamma,
            weight_mode=args.weight_mode,
        )
        print(f"Resampling: warmup={args.warmup_epochs}ep, gamma={args.gamma}, weight_mode={args.weight_mode}")
        print(f"Distribution: {sampler.get_distribution_info()['label_distribution']}")

    dataloaders = {
        'train': torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batchsize_per_gpu,
            drop_last=True,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
        ),
        'test': torch.utils.data.DataLoader(
            test_dataset,
            batch_size=args.batchsize_per_gpu,
            drop_last=True,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        ),
    }
    return dataloaders, sampler


def main():
    parser = make_parser()
    args = parser.parse_args()
    if not (args.shapevae_checkpoint or args.pretrained_weights or args.resume):
        parser.error("fresh training requires --shapevae_checkpoint")
    if args.test_only and not (args.pretrained_weights or args.resume):
        parser.error("--test_only requires a PolyAnything checkpoint")
    if not torch.cuda.is_available():
        parser.error("training requires a CUDA GPU with FlashAttention 2 support")

    accelerator, logger = setup_accelerator_and_logger(args)
    accelerator.init_trackers(project_name="PolyAnything", config={
        key: value for key, value in vars(args).items() if value is not None
    })
    set_seed(args.seed, device_specific=True)
    dataloaders, sampler = build_dataloaders(args)
    model = SingleGPT_PAE(args).float()
    do_train(args, model, dataloaders, logger, accelerator, sampler=sampler)


if __name__ == "__main__":
    main()
