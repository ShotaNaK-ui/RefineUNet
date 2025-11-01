# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import copy
import os
import os.path as osp
import time
import warnings
# os.environ["CUDA_VISIBLE_DEVICES"]="0"
import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.runner import get_dist_info, init_dist
from mmcv.utils import get_git_hash

from mmdet import __version__
from mmdet.apis import init_random_seed, set_random_seed
from apis.train import train_detector
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
from mmdet.utils import collect_env, get_root_logger
from models import *

from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

import os
import os.path as osp
import re
import torch

# # === Add: resume from latest iter checkpoint ===
# def _find_latest_ckpt(work_dir: str):
#     """work_dir から再開用 ckpt を探す（last_checkpoint > latest.pth > iter_*.pth > epoch_*.pth）"""
#     if not work_dir or not osp.isdir(work_dir):
#         return None
#     # 1) MM 系が書く last_checkpoint を最優先
#     last_txt = osp.join(work_dir, 'last_checkpoint')
#     if osp.isfile(last_txt):
#         with open(last_txt, 'r') as f:
#             p = f.readline().strip()
#         if p and not osp.isabs(p):
#             p = osp.join(work_dir, p)
#         if osp.isfile(p):
#             return p
#     # 2) latest.pth
#     p = osp.join(work_dir, 'latest.pth')
#     if osp.isfile(p):
#         return p
#     # 3) iter_*.pth（IterBased のとき）
#     iters = []
#     epochs = []
#     for fname in os.listdir(work_dir):
#         m = re.match(r'^iter_(\d+)\.pth$', fname)
#         if m:
#             iters.append((int(m.group(1)), osp.join(work_dir, fname)))
#         m2 = re.match(r'^epoch_(\d+)\.pth$', fname)
#         if m2:
#             epochs.append((int(m2.group(1)), osp.join(work_dir, fname)))
#     if iters:
#         iters.sort(reverse=True)
#         return iters[0][1]
#     if epochs:
#         epochs.sort(reverse=True)
#         return epochs[0][1]
#     return None

# def _read_last_iter(ckpt_path: str):
#     """checkpoint の meta から最後の iter を読む。なければファイル名から推定。"""
#     try:
#         obj = torch.load(ckpt_path, map_location='cpu')
#         meta = obj.get('meta', {}) if isinstance(obj, dict) else {}
#         it = meta.get('iter') or meta.get('iteration')
#         if isinstance(it, (int, float)):
#             return int(it)
#     except Exception:
#         pass
#     # ファイル名が iter_*.pth の場合はそこから復元
#     m = re.search(r'iter_(\d+)\.pth$', ckpt_path)
#     if m:
#         return int(m.group(1))
#     return None


# # === End Add ===


checkpoint_file = '/Volumes/csbdeep18/A_Shota_nak/CT_seg/self-supervised-anatomical-embedding-v2/dir/viggin/Self-supervised_Anatomical_Embeddings/checkpoints/SAMv2_iter_20000.pth'

def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--auto-resume',
        action='store_true',
        help='resume from the latest checkpoint automatically')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
        '(only applicable to non-distributed training)')
    
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    parser.add_argument('--is_checkpoint', action='store_true', help='チェックポイントを使用するかどうか(なければFalse,あればTrue)')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file (deprecate), '
        'change to --cfg-options instead.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.cfg_options:
        raise ValueError(
            '--options and --cfg-options cannot be both '
            'specified, --options is deprecated in favor of --cfg-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --cfg-options')
        args.cfg_options = args.options

    return args


def main():
    args = parse_args()
    print("get config:::",args.config)
    args.no_validate=True
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    cfg.auto_resume = args.auto_resume

    # resume_path = _find_latest_ckpt(cfg.work_dir)

    # if resume_path and osp.isfile(resume_path):
    #     # --- MMDetection 2.x (MMCV) 互換：optimizer/state/iter を含めて完全再開 ---
    #     cfg.resume_from = resume_path
    #     # --- MMEngine 3.x 系の互換：load_from + resume フラグ ---
    #     cfg.load_from = resume_path
    #     cfg.resume = True  # Runner が iter/optimizer を復元
    
    #     last_iter = _read_last_iter(resume_path)
    #     if last_iter is not None:
    #         print(f'[resume] Found checkpoint: {resume_path}  (last_iter={last_iter})')
    #         print(f'[resume] Training will continue from iter {last_iter + 1}.')
    #     else:
    #         print(f'[resume] Found checkpoint: {resume_path}  (iter unknown; will let Runner handle)')
    
    # else:
    #     # 見つからなければ新規学習
    #     cfg.resume_from = None
    #     cfg.resume = False
    #     print('[resume] No checkpoint found in work_dir; starting from iter 1.')

    
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
        if len(cfg.gpu_ids) > 1:
            warnings.warn(
                f'We treat {cfg.gpu_ids} as gpu-ids, and reset to '
                f'{cfg.gpu_ids[0:1]} as gpu-ids to avoid potential error in '
                'non-distribute training time.')
            cfg.gpu_ids = cfg.gpu_ids[0:1]
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
        # re-set gpu_ids with distributed training mode
        _, world_size = get_dist_info()
        cfg.gpu_ids = range(world_size)

    # create work_dir
    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    # dump config
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))
    # init the logger before other steps
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)

    # init the meta dict to record some important information such as
    # environment info and seed, which will be logged
    meta = dict()
    # log env info
    env_info_dict = collect_env()
    env_info = '\n'.join([(f'{k}: {v}') for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info
    meta['config'] = cfg.pretty_text
    # log some basic info
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    # set random seeds
    seed = init_random_seed(args.seed)
    logger.info(f'Set random seed to {seed}, '
                f'deterministic: {args.deterministic}')
    set_random_seed(seed, deterministic=args.deterministic)
    cfg.seed = seed
    meta['seed'] = seed
    meta['exp_name'] = osp.basename(args.config)

    model = build_detector(
        cfg.model,)
    model.init_weights()
    if args.is_checkpoint:
        print("load checkpoints...")
        checkpoint = load_checkpoint(model, checkpoint_file,strict=False)
    else:
        print("not load checkpoints...")
    print("cfg.workflow is ",cfg.workflow)
    datasets = build_dataset(cfg.data.train)
    # if len(cfg.workflow) == 2:
    #     val_dataset = copy.deepcopy(cfg.data.val)
    #     val_dataset.pipeline = cfg.data.train.pipeline
    #     datasets.append(build_dataset(val_dataset))
    # if cfg.checkpoint_config is not None:
    #     # save mmdet version, config file content and class names in
    #     # checkpoints as meta data
    #     cfg.checkpoint_config.meta = dict(
    #         mmdet_version=__version__ + get_git_hash()[:7],
    #         CLASSES=datasets[0].CLASSES)
    # add an attribute for visualization convenience
    #model.CLASSES = datasets[0].CLASSES
    print("args.no_validate is ",args.no_validate)
    #work_dir
    with open("work_dir.txt", "w", encoding="utf-8") as f:
        print("save point is ",cfg.work_dir,file=f)
    train_detector(
        model,
        datasets,
        cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)


if __name__ == '__main__':
    main()
