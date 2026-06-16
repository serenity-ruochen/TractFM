#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export subject-wise streamline embeddings, labels, coordinates, and optional final-block attention.

Notes
- keeps the original project CLI flow: create_parser -> load_args -> adaptive_args
- saves one compressed .npz per (split, subject, augmentation)
- uses the same 1600-class model structure for both org / tract checkpoints
- coarse labels are derived by applying cluster2tract_label() to fine ids, matching the repo logic
"""

import os
import sys
import json
import time
from pathlib import Path
from collections import defaultdict

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data

from utils.logger import create_logger
from datasets.dataset import SubjectWiseBatchSampler
from utils.funcs import unify_path, makepath, fix_seed, obtain_TractClusterMapping, cluster2tract_label
from utils.cli import create_parser, load_args, adaptive_args
from train_test.train import load_datasets, load_model


def add_extra_args(parser):
    parser.add_argument('--feature_out_subdir', type=str, default='log_Feat_Label_Attn',
                        help='Output sub-directory under args.out_path.')
    parser.add_argument('--weight_prefix', type=str, default='org', choices=['org', 'tract'],
                        help='Which checkpoint prefix to use.')
    parser.add_argument('--save_splits', nargs='+', default=['train', 'val', 'test'],
                        choices=['train', 'val', 'test'],
                        help='Dataset splits to export.')
    parser.add_argument('--shuffle_subjects_for_export', action='store_true',
                        help='Shuffle subject order inside SubjectWiseBatchSampler.')
    parser.add_argument('--save_attention', action='store_true',
                        help='If set, also save final transformer self-attention.')
    parser.add_argument('--save_attention_all_subjects', action='store_true',
                        help='If set, save attention for every exported subject. Can be large.')
    parser.add_argument('--attn_subject_ids', nargs='*', type=int, default=None,
                        help='Only save attention for these subject ids. Overrides attn_max_subjects_per_split.')
    parser.add_argument('--attn_max_subjects_per_split', type=int, default=1,
                        help='When save_attention is enabled and no explicit ids are given, save attention for at most this many subjects per split.')
    parser.add_argument('--save_headwise_attention', action='store_true',
                        help='Also save per-head attention [H, N, N]. Default only saves head-averaged attention.')
    parser.add_argument('--attention_topk', type=int, default=32,
                        help='Save top-k neighbors from averaged attention for each streamline.')
    parser.add_argument('--attention_dtype', type=str, default='float16', choices=['float16', 'float32'],
                        help='Storage dtype for saved attention arrays.')
    parser.add_argument('--input_path_override', type=str, default='',
                        help='Optional manual override for args.input_path.')
    parser.add_argument('--embedding_dtype', type=str, default='float16', choices=['float16', 'float32'],
                        help='Storage dtype for embedding arrays.')
    parser.add_argument('--points_dtype', type=str, default='float16', choices=['float16', 'float32'],
                        help='Storage dtype for streamline xyz arrays.')
    return parser


def prepare_output_paths(args):
    args.input_path = unify_path(args.input_path)
    args.out_path_base = unify_path(args.out_path_base)
    args.out_path = os.path.join(args.out_path_base)
    args.out_log_path = os.path.join(args.out_path, args.feature_out_subdir)
    args.subject_feat_dir = os.path.join(args.out_log_path, 'subject_npz')
    args.meta_dir = os.path.join(args.out_log_path, 'meta')
    makepath(args.out_log_path)
    makepath(args.subject_feat_dir)
    makepath(args.meta_dir)
    return args


def _make_subject_loader(dataset, args):
    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=SubjectWiseBatchSampler(
            dataset.new_subidx.flatten(),
            samples_per_subject=args.num_fiber_per_brain,
            num_subjects_per_batch=args.num_subjects_per_batch,
            shuffle=args.shuffle_subjects_for_export,
        ),
        num_workers=16,
        pin_memory=True,
    )


def load_export_loaders(args, logger):
    loaders = []
    test_label_names = None
    for split_name in args.save_splits:
        if split_name == 'test':
            _, test_dataset = load_datasets(eval_split='test', args=args, test=True, logger=logger)
            loaders.append(('test', _make_subject_loader(test_dataset, args)))
            test_label_names = list(test_dataset.label_names)
        elif split_name == 'val':
            _, val_dataset = load_datasets(eval_split='val', args=args, test=False, logger=logger)
            loaders.append(('val', _make_subject_loader(val_dataset, args)))
            if test_label_names is None:
                test_label_names = list(val_dataset.label_names)
        elif split_name == 'train':
            train_dataset, _ = load_datasets(eval_split='val', args=args, test=False, logger=logger)
            loaders.append(('train', _make_subject_loader(train_dataset, args)))
            if test_label_names is None:
                test_label_names = list(train_dataset.label_names)
        else:
            raise ValueError('Unsupported split: {}'.format(split_name))

    if test_label_names is None:
        raise RuntimeError('Failed to load any dataset split.')

    num_classes = 1600
    return loaders, test_label_names, num_classes


def decide_save_attention(args, split_name, subject_id, saved_subjects_by_split):
    if not args.save_attention:
        return False
    if args.save_attention_all_subjects:
        saved_subjects_by_split[split_name].add(subject_id)
        return True
    if args.attn_subject_ids is not None and len(args.attn_subject_ids) > 0:
        keep = int(subject_id) in set(int(x) for x in args.attn_subject_ids)
        if keep:
            saved_subjects_by_split[split_name].add(subject_id)
        return keep
    if subject_id in saved_subjects_by_split[split_name]:
        return True
    if len(saved_subjects_by_split[split_name]) < int(args.attn_max_subjects_per_split):
        saved_subjects_by_split[split_name].add(subject_id)
        return True
    return False


class FinalAttentionExtractor:
    """Capture the final self-attention map from feat_encoder."""

    def __init__(self, net, logger=None):
        self.net = net
        self.logger = logger
        self.target_name = None
        self.target_module = None
        self.mode = None
        self.handles = []
        self.orig_forward = None
        self.cached_input = None
        self.last_attn = None
        self._find_target_module()

    def _log(self, msg):
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg)

    def _find_target_module(self):
        search_root = self.net
        if hasattr(self.net, 'model') and hasattr(self.net.model, 'feat_encoder'):
            search_root = self.net.model.feat_encoder
            prefix = 'model.feat_encoder'
        else:
            prefix = 'net'

        candidates = []
        for name, module in search_root.named_modules():
            full_name = prefix if name == '' else '{}.{}'.format(prefix, name)
            depth = full_name.count('.')
            if isinstance(module, nn.MultiheadAttention):
                candidates.append((3, depth, full_name, module, 'mha'))
            elif hasattr(module, 'qkv') and hasattr(module, 'num_heads'):
                candidates.append((2, depth, full_name, module, 'vit_qkv'))
            elif 'attn' in full_name.lower():
                candidates.append((1, depth, full_name, module, 'unknown_attn'))

        if len(candidates) == 0:
            self._log('[Attention] No candidate attention module found. Attention export will be skipped.')
            return

        candidates = sorted(candidates, key=lambda x: (x[0], x[1], x[2]))
        _, _, full_name, module, mode = candidates[-1]
        self.target_name = full_name
        self.target_module = module
        self.mode = mode
        self._log('[Attention] Selected final attention module: {} (mode={})'.format(self.target_name, self.mode))
        if self.mode == 'unknown_attn':
            self._log('[Attention] Warning: module name looks like attention, but true weights may be unavailable.')

    def install(self):
        self.clear()
        if self.target_module is None:
            return

        if self.mode == 'mha':
            self.orig_forward = self.target_module.forward

            def patched_forward(*args, **kwargs):
                kwargs['need_weights'] = True
                kwargs['average_attn_weights'] = False
                return self.orig_forward(*args, **kwargs)

            self.target_module.forward = patched_forward

            def hook_fn(module, inputs, outputs):
                if isinstance(outputs, tuple) and len(outputs) >= 2 and outputs[1] is not None:
                    self.last_attn = outputs[1].detach().cpu()

            self.handles.append(self.target_module.register_forward_hook(hook_fn))

        elif self.mode == 'vit_qkv':
            def pre_hook(module, inputs):
                if len(inputs) == 0:
                    self.cached_input = None
                    return
                x = inputs[0]
                if isinstance(x, (tuple, list)):
                    x = x[0]
                self.cached_input = x.detach()

            def fwd_hook(module, inputs, outputs):
                if self.cached_input is None:
                    return
                x = self.cached_input
                if x.ndim != 3:
                    return
                if x.shape[1] == 1 and x.shape[0] > 1:
                    x = x.transpose(0, 1)
                B, N, C = x.shape
                num_heads = int(module.num_heads)
                head_dim = C // num_heads
                scale = getattr(module, 'scale', head_dim ** -0.5)
                qkv = module.qkv(x)
                qkv = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
                attn = (q * scale) @ k.transpose(-2, -1)
                attn = attn.softmax(dim=-1)
                self.last_attn = attn.detach().cpu()

            self.handles.append(self.target_module.register_forward_pre_hook(pre_hook))
            self.handles.append(self.target_module.register_forward_hook(fwd_hook))

        else:
            def generic_hook(module, inputs, outputs):
                tensor = None
                if torch.is_tensor(outputs):
                    tensor = outputs
                elif isinstance(outputs, (tuple, list)):
                    for item in outputs:
                        if torch.is_tensor(item):
                            tensor = item
                            break
                if tensor is not None and tensor.ndim >= 3 and tensor.shape[-1] == tensor.shape[-2]:
                    self.last_attn = tensor.detach().cpu()

            self.handles.append(self.target_module.register_forward_hook(generic_hook))

    def clear(self):
        self.last_attn = None
        self.cached_input = None

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        if self.orig_forward is not None and self.target_module is not None:
            self.target_module.forward = self.orig_forward
            self.orig_forward = None

    def get_numpy(self):
        if self.last_attn is None:
            return None, None
        attn = self.last_attn
        if attn.ndim == 4:
            attn = attn.squeeze(0)
            headwise = attn.numpy()
            avg = headwise.mean(axis=0)
            return avg, headwise
        if attn.ndim == 3:
            # [H, N, N] or [B, N, N]
            headwise = attn.numpy()
            avg = headwise.mean(axis=0)
            return avg, headwise
        if attn.ndim == 2:
            avg = attn.numpy()
            return avg, None
        return None, None


def cast_array_dtype(arr, dtype_name):
    if arr is None:
        return None
    if dtype_name == 'float16':
        return arr.astype(np.float16)
    return arr.astype(np.float32)


def compute_attention_topk(attn_avg, topk=32):
    if attn_avg is None:
        return None, None
    N = attn_avg.shape[0]
    if N == 0:
        return None, None
    k = min(int(topk), max(N - 1, 1))
    work = attn_avg.copy()
    if work.shape[0] == work.shape[1]:
        np.fill_diagonal(work, -np.inf)
    idx = np.argpartition(work, -k, axis=1)[:, -k:]
    vals = np.take_along_axis(work, idx, axis=1)
    order = np.argsort(vals, axis=1)[:, ::-1]
    idx = np.take_along_axis(idx, order, axis=1)
    vals = np.take_along_axis(attn_avg, idx, axis=1)
    return idx.astype(np.int32), vals.astype(np.float32)


def build_label_helpers(fine_label_names, ordered_tract_cluster_mapping_dict):
    fine_label_names = [str(x) for x in fine_label_names]
    fine_id_to_name = {int(i): str(name) for i, name in enumerate(fine_label_names)}

    tract_name_list = [str(x) for x in ordered_tract_cluster_mapping_dict.keys()]
    fine_ids = np.arange(len(fine_label_names), dtype=np.int32)
    coarse_ids = cluster2tract_label(fine_ids.copy(), ordered_tract_cluster_mapping_dict, output_lst=False).astype(np.int32)

    fine_id_to_coarse_id = {int(i): int(c) for i, c in enumerate(coarse_ids.tolist())}
    fine_id_to_coarse_name = {}
    for fine_id, coarse_id in fine_id_to_coarse_id.items():
        if 0 <= coarse_id < len(tract_name_list):
            fine_id_to_coarse_name[fine_id] = tract_name_list[coarse_id]
        else:
            fine_id_to_coarse_name[fine_id] = 'Unknown'

    helpers = {
        'fine_label_names': fine_label_names,
        'tract_name_list': tract_name_list,
        'fine_id_to_name': fine_id_to_name,
        'fine_id_to_coarse_name': fine_id_to_coarse_name,
        'fine_id_to_coarse_id': fine_id_to_coarse_id,
        'other_label_id': int(len(tract_name_list) - 1),
    }
    return helpers


def subject_forward(data, net, device, label_helpers, args, attention_extractor=None, save_attention=False):
    points, label, subject_id = data
    assert subject_id.max() == subject_id.min(), 'Each export batch must contain exactly one subject.'

    subject_id = int(subject_id[0].item())
    fine_label_id = label[:, 0].detach().cpu().numpy().astype(np.int32)
    fine_label_name = np.array([label_helpers['fine_id_to_name'][int(x)] for x in fine_label_id])
    coarse_label_id = np.array([label_helpers['fine_id_to_coarse_id'][int(x)] for x in fine_label_id], dtype=np.int32)
    coarse_label_name = np.array([label_helpers['fine_id_to_coarse_name'][int(x)] for x in fine_label_id])

    points_xyz = cast_array_dtype(points.detach().cpu().numpy().astype(np.float32), args.points_dtype)
    points_model = points.transpose(2, 1).to(device)

    net = net.eval()
    if attention_extractor is not None:
        attention_extractor.clear()

    with torch.no_grad():
        streamline_tokens = net.model.streamline_encoder(points_model)
        embedding = net.model.feat_encoder(streamline_tokens)

    if torch.is_tensor(embedding):
        embedding = embedding.detach().cpu().numpy()
    else:
        raise TypeError('feat_encoder output is not a torch.Tensor. Please adapt the export script to your model.')

    if embedding.ndim == 3:
        if embedding.shape[0] == 1:
            embedding = embedding[0]
        elif embedding.shape[1] == 1:
            embedding = embedding[:, 0]
        else:
            raise ValueError('Unexpected embedding shape: {}'.format(tuple(embedding.shape)))
    elif embedding.ndim != 2:
        raise ValueError('Unexpected embedding shape: {}'.format(tuple(embedding.shape)))

    attn_avg, attn_heads = None, None
    attn_topk_idx, attn_topk_weight = None, None
    if save_attention and attention_extractor is not None:
        attn_avg, attn_heads = attention_extractor.get_numpy()
        if attn_avg is not None:
            attn_topk_idx, attn_topk_weight = compute_attention_topk(attn_avg, topk=args.attention_topk)

    record = {
        'subject_id': subject_id,
        'points_xyz': points_xyz,
        'embedding': cast_array_dtype(embedding.astype(np.float32), args.embedding_dtype),
        'fine_label_id': fine_label_id,
        'fine_label_name': fine_label_name,
        'coarse_label_id': coarse_label_id,
        'coarse_label_name': coarse_label_name,
        'attn_avg': cast_array_dtype(attn_avg, args.attention_dtype),
        'attn_heads': cast_array_dtype(attn_heads, args.attention_dtype),
        'attn_topk_idx': attn_topk_idx,
        'attn_topk_weight': attn_topk_weight,
    }
    return record


def save_subject_record(record, split_name, aug_idx, args, weight_prefix):
    subject_id = int(record['subject_id'])
    filename = '{}_{}_subject{:05d}_aug{:02d}.npz'.format(weight_prefix, split_name, subject_id, aug_idx)
    save_path = os.path.join(args.subject_feat_dir, filename)

    save_dict = {
        'subject_id': np.array(subject_id, dtype=np.int32),
        'split': np.array(split_name),
        'aug_idx': np.array(aug_idx, dtype=np.int32),
        'weight_prefix': np.array(weight_prefix),
        'points_xyz': record['points_xyz'],
        'embedding': record['embedding'],
        'fine_label_id': record['fine_label_id'],
        'fine_label_name': record['fine_label_name'],
        'coarse_label_id': record['coarse_label_id'],
        'coarse_label_name': record['coarse_label_name'],
    }

    if record['attn_avg'] is not None:
        save_dict['attn_avg'] = record['attn_avg']
    if args.save_headwise_attention and record['attn_heads'] is not None:
        save_dict['attn_heads'] = record['attn_heads']
    if record['attn_topk_idx'] is not None:
        save_dict['attn_topk_idx'] = record['attn_topk_idx']
    if record['attn_topk_weight'] is not None:
        save_dict['attn_topk_weight'] = record['attn_topk_weight']

    np.savez_compressed(save_path, **save_dict)
    return save_path


def dump_metadata(args, label_helpers, ordered_tract_cluster_mapping_dict):
    meta = {
        'fine_label_names': [str(x) for x in label_helpers['fine_label_names']],
        'tract_name_list': [str(x) for x in label_helpers['tract_name_list']],
        'coarse_id_to_name': {str(i): str(name) for i, name in enumerate(label_helpers['tract_name_list'])},
        'fine_to_coarse_id': {str(i): int(label_helpers['fine_id_to_coarse_id'][i]) for i in range(len(label_helpers['fine_label_names']))},
        'fine_to_coarse_name': {str(i): str(label_helpers['fine_id_to_coarse_name'][i]) for i in range(len(label_helpers['fine_label_names']))},
        'other_label_id': int(label_helpers['other_label_id']),
        'ordered_tract_cluster_mapping_dict': {
            str(k): [str(x) for x in v] for k, v in ordered_tract_cluster_mapping_dict.items()
        },
    }
    meta_path = os.path.join(args.meta_dir, 'label_metadata.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta_path


if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    parser = create_parser()
    parser = add_extra_args(parser)
    args = parser.parse_args()

    args_path = os.path.join(args.out_path_base, 'cli_args.txt')
    args = load_args(args_path, args)
    fix_seed(args.manualSeed)
    args = adaptive_args(args)

    if len(args.input_path_override) > 0:
        args.input_path = args.input_path_override

    prepare_output_paths(args)

    ordered_tract_cluster_mapping_dict = obtain_TractClusterMapping()
    logger = create_logger(args.out_log_path)
    logger.info('=' * 70)
    logger.info(args)
    logger.info('=' * 70)

    loaders, fine_label_names, num_classes = load_export_loaders(args, logger)
    label_helpers = build_label_helpers(fine_label_names, ordered_tract_cluster_mapping_dict)
    meta_path = dump_metadata(args, label_helpers, ordered_tract_cluster_mapping_dict)
    logger.info('Saved label metadata to {}'.format(meta_path))

    args.weight_path = os.path.join(args.out_path, 'best_{}_{}_model.pth'.format(args.weight_prefix, args.best_metric))
    logger.info('Load best {} {} model from {}'.format(args.weight_prefix, args.best_metric, args.weight_path))
    net = load_model(args, num_classes, device, test=True)

    attention_extractor = None
    if args.save_attention:
        attention_extractor = FinalAttentionExtractor(net, logger=logger)
        attention_extractor.install()

    time_start = time.time()
    subject_aug_counter = defaultdict(int)
    saved_subjects_by_split = defaultdict(set)
    index_records = []

    with torch.no_grad():
        for split_name, loader in loaders:
            logger.info('Export split: {}'.format(split_name))
            for batch_idx, data in enumerate(loader, start=0):
                subject_id_tensor = data[-1]
                current_subject_id = int(subject_id_tensor[0].item())
                save_attention_this_batch = decide_save_attention(
                    args, split_name, current_subject_id, saved_subjects_by_split
                )

                record = subject_forward(
                    data=data,
                    net=net,
                    device=device,
                    label_helpers=label_helpers,
                    args=args,
                    attention_extractor=attention_extractor,
                    save_attention=save_attention_this_batch,
                )

                subject_id = int(record['subject_id'])
                aug_key = (split_name, subject_id)
                aug_idx = subject_aug_counter[aug_key]
                subject_aug_counter[aug_key] += 1

                save_path = save_subject_record(record, split_name, aug_idx, args, args.weight_prefix)
                has_attention = record['attn_avg'] is not None

                index_records.append({
                    'split': split_name,
                    'subject_id': subject_id,
                    'aug_idx': aug_idx,
                    'weight_prefix': args.weight_prefix,
                    'save_path': save_path,
                    'num_streamlines': int(record['embedding'].shape[0]),
                    'embedding_dim': int(record['embedding'].shape[1]),
                    'has_attention': bool(has_attention),
                })

                if batch_idx % 10 == 0:
                    logger.info('[{}] batch {:04d} | subject={} | aug_idx={} | feat_shape={} | attention={}'.format(
                        split_name,
                        batch_idx,
                        subject_id,
                        aug_idx,
                        tuple(record['embedding'].shape),
                        has_attention,
                    ))

    if attention_extractor is not None:
        attention_extractor.remove()

    index_path = os.path.join(args.meta_dir, 'export_index.json')
    with open(index_path, 'w', encoding='utf-8') as f:
        json.dump(index_records, f, indent=2, ensure_ascii=False)

    time_end = time.time()
    logger.info('Saved {} subject exports to {}'.format(len(index_records), args.subject_feat_dir))
    logger.info('Export index saved to {}'.format(index_path))
    logger.info('Total processing time: {:.2f}s'.format(time_end - time_start))
