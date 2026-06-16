#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run the trained model subject-by-subject and directly export random qualitative
attention examples without saving full attention matrices to disk.

Updated behavior
- follows the same CLI flow as inference_save_feat_labels_attn.py:
  create_parser -> load_args -> adaptive_args
- loads one checkpoint (same 1600-class architecture for both org / tract weights)
- iterates subject-wise over chosen splits
- for selected subjects, computes the final self-attention once
- randomly picks a few query streamlines (preferably one random streamline per random tract)
- each run creates a timestamped folder under:
    <args.out_path>/log_Attention_Examples/<timestamp>/
- each exported query gets its own folder:
    .../queries/exXXX_<split>_subjectXXXXX_augXX_qXXXXX_<attn_tag>/
- no global csv/figures folders
- for each query folder, save:
    1) figures (optional, same as before, but inside the query folder)
    2) one numpy dict via np.save(..., allow_pickle=True), containing:
       a) all xyz coordinates for all streamlines
       b) the query streamline index
       c) attention weights from the query to all other streamlines
       d) tract labels for all streamlines
"""

import os
import sys
import json
import time
import math
import random
from pathlib import Path
from collections import defaultdict

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from utils.logger import create_logger
from datasets.dataset import SubjectWiseBatchSampler
from utils.funcs import (
    unify_path,
    makepath,
    fix_seed,
    obtain_TractClusterMapping,
    cluster2tract_label,
    obtain_TractFullName,
)
from utils.cli import create_parser, load_args, adaptive_args
from train_test.train import load_datasets, load_model


def add_extra_args(parser):
    parser.add_argument('--examples_out_subdir', type=str, default='log_Attention_Examples',
                        help='Output sub-directory under args.out_path.')
    parser.add_argument('--weight_prefix', type=str, default='org', choices=['org', 'tract'],
                        help='Which checkpoint prefix to use.')
    parser.add_argument('--save_splits', nargs='+', default=['test'],
                        choices=['train', 'val', 'test'],
                        help='Dataset splits to scan for random qualitative examples.')
    parser.add_argument('--shuffle_subjects_for_export', action='store_true', default=True,
                        help='Shuffle subject order inside SubjectWiseBatchSampler.')
    parser.add_argument('--input_path_override', type=str, default='',
                        help='Optional manual override for args.input_path.')

    parser.add_argument('--num_examples', type=int, default=36,
                        help='Total number of figures to export across all splits.')
    parser.add_argument('--max_examples_per_subject', type=int, default=2,
                        help='Maximum examples exported from one subject pass.')
    parser.add_argument('--random_examples_per_subject', action='store_true', default=True,
                        help='If set, each sampled subject contributes a random count in [1, max_examples_per_subject].')
    parser.add_argument('--max_subjects_per_split', type=int, default=24,
                        help='Stop scanning a split after this many subjects have been processed. <=0 means no limit.')
    parser.add_argument('--subject_ids', nargs='*', type=int, default=None,
                        help='Optional explicit subject ids to consider. If set, only these subjects are used.')

    parser.add_argument('--query_selection', type=str, default='preferred_tract',
                        choices=['preferred_tract', 'random_tract', 'random_streamline'],
                        help='How to choose query streamlines inside a subject.')
    parser.add_argument('--exclude_other', action='store_true', default=True,
                        help='Exclude the Other coarse tract from query candidates.')
    parser.add_argument('--seed', type=int, default=13,
                        help='Random seed for subject/query selection and context sampling.')

    parser.add_argument('--tract_whitelist', nargs='*',
                        default=['UF', 'AF', 'CST', 'CB', 'ILF', 'IOFF', 'CC3', 'CC5'],
                        help='Preferred tract abbreviations or full names for qualitative examples. Default focuses on more interpretable tracts.')
    parser.add_argument('--examples_per_tract', type=int, default=1,
                        help='At most how many query streamlines to sample from one tract inside one subject.')
    parser.add_argument('--allow_fallback_random_tracts', action='store_true', default=True,
                        help='If no preferred tracts are present in a subject, fall back to random available tracts.')

    parser.add_argument('--attn_source', type=str, default='avg', choices=['avg', 'head'],
                        help='Use averaged attention over heads, or one explicit head.')
    parser.add_argument('--head_idx', type=int, default=0,
                        help='Used only when --attn_source head.')
    parser.add_argument('--topk', type=int, default=20,
                        help='How many attended neighbors to use for qualitative visualization.')

    parser.add_argument('--context_mode', type=str, default='random', choices=['random', 'all', 'none'],
                        help='How to draw non-topk streamlines in the figure.')
    parser.add_argument('--context_size', type=int, default=400,
                        help='Number of background streamlines to draw when context_mode=random.')
    parser.add_argument('--context_fraction', type=float, default=0.0,
                        help='Optional fraction of context streamlines to draw. If > 0, it overrides context_size before max cap.')
    parser.add_argument('--context_max_draw', type=int, default=2500,
                        help='Hard cap on background streamlines actually drawn.')

    parser.add_argument('--view_mode', type=str, default='both', choices=['proj', '3d', 'both'],
                        help='Projection views only, 3D only, or both in one figure.')
    parser.add_argument('--use_global_bounds', action='store_true',
                        help='Use all streamlines to set plot bounds, even if only a subset is drawn.')
    parser.add_argument('--elev', type=float, default=20.0,
                        help='3D camera elevation angle.')
    parser.add_argument('--azim', type=float, default=-60.0,
                        help='3D camera azimuth angle.')
    parser.add_argument('--dpi', type=int, default=220)
    parser.add_argument('--save_formats', nargs='+', default=['png'], choices=['png', 'svg', 'pdf'],
                        help='Figure formats to save. Example: --save_formats png svg')
    parser.add_argument('--save_manifest_json', action='store_true', default=True,
                        help='Write a manifest JSON describing all exported examples.')
    return parser


def make_timestamp():
    return time.strftime('%Y%m%d-%H%M%S')


def prepare_output_paths(args):
    args.input_path = unify_path(args.input_path)
    args.out_path_base = unify_path(args.out_path_base)
    args.out_path = os.path.join(args.out_path_base)

    args.examples_root_dir = os.path.join(args.out_path, args.examples_out_subdir)
    makepath(args.examples_root_dir)

    args.run_timestamp = make_timestamp()
    args.out_log_path = os.path.join(args.examples_root_dir, args.run_timestamp)
    args.meta_dir = os.path.join(args.out_log_path, 'meta')
    args.query_root_dir = os.path.join(args.out_log_path, 'queries')

    makepath(args.out_log_path)
    makepath(args.meta_dir)
    makepath(args.query_root_dir)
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
    fine_label_names = None
    for split_name in args.save_splits:
        if split_name == 'test':
            _, ds = load_datasets(eval_split='test', args=args, test=True, logger=logger)
            loaders.append((split_name, _make_subject_loader(ds, args)))
            if fine_label_names is None:
                fine_label_names = list(ds.label_names)
        elif split_name == 'val':
            _, ds = load_datasets(eval_split='val', args=args, test=False, logger=logger)
            loaders.append((split_name, _make_subject_loader(ds, args)))
            if fine_label_names is None:
                fine_label_names = list(ds.label_names)
        elif split_name == 'train':
            ds, _ = load_datasets(eval_split='val', args=args, test=False, logger=logger)
            loaders.append((split_name, _make_subject_loader(ds, args)))
            if fine_label_names is None:
                fine_label_names = list(ds.label_names)
        else:
            raise ValueError(f'Unsupported split: {split_name}')

    if fine_label_names is None:
        raise RuntimeError('No dataset split was loaded.')
    return loaders, fine_label_names, 1600


class FinalAttentionExtractor:
    """Capture the final self-attention weights from the last attention block."""

    def __init__(self, net, logger=None):
        self.net = net
        self.logger = logger
        self.target_name = None
        self.target_module = None
        self.mode = None
        self.handles = []
        self.orig_forward = None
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
            full_name = prefix if name == '' else f'{prefix}.{name}'
            depth = full_name.count('.')
            if isinstance(module, nn.MultiheadAttention):
                candidates.append((3, depth, full_name, module, 'mha'))
            elif hasattr(module, 'qkv') and hasattr(module, 'num_heads'):
                candidates.append((2, depth, full_name, module, 'vit_qkv'))
            elif 'attn' in full_name.lower():
                candidates.append((1, depth, full_name, module, 'unknown_attn'))

        if not candidates:
            self._log('[Attention] No candidate attention module found.')
            return
        candidates = sorted(candidates, key=lambda x: (x[0], x[1], x[2]))
        _, _, full_name, module, mode = candidates[-1]
        self.target_name = full_name
        self.target_module = module
        self.mode = mode
        self._log(f'[Attention] Selected final attention module: {full_name} (mode={mode})')

    def install(self):
        self.remove()
        if self.target_module is None:
            return
        if self.mode != 'mha':
            raise NotImplementedError('This script currently supports nn.MultiheadAttention only.')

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

    def clear(self):
        self.last_attn = None

    def remove(self):
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []
        if self.target_module is not None and self.orig_forward is not None:
            self.target_module.forward = self.orig_forward
        self.orig_forward = None
        self.clear()

    def get_numpy(self):
        if self.last_attn is None:
            return None, None
        attn = self.last_attn
        if attn.ndim == 4:
            if attn.shape[0] == 1:
                attn = attn[0]
            else:
                attn = attn.mean(dim=0)
        if attn.ndim == 3:
            headwise = attn.numpy().astype(np.float32)
            avg = headwise.mean(axis=0)
            return avg, headwise
        if attn.ndim == 2:
            avg = attn.numpy().astype(np.float32)
            return avg, None
        return None, None


def build_label_helpers(fine_label_names):
    ordered_tract_cluster_mapping_dict = obtain_TractClusterMapping()
    tract_abbrev_list = [str(x) for x in ordered_tract_cluster_mapping_dict.keys()]
    tract_full_dict = obtain_TractFullName()
    tract_full_list = [tract_full_dict.get(abbrev, str(abbrev)) for abbrev in tract_abbrev_list[:-1]] + ['Other']

    fine_label_names = [str(x) for x in fine_label_names]
    fine_id = np.arange(len(fine_label_names), dtype=np.int32)
    coarse_id = cluster2tract_label(fine_id.copy(), ordered_tract_cluster_mapping_dict, output_lst=False).astype(np.int32)

    helpers = {
        'fine_label_names': fine_label_names,
        'tract_abbrev_list': tract_abbrev_list,
        'tract_full_list': tract_full_list,
        'other_label_id': int(len(tract_abbrev_list) - 1),
        'fine_to_coarse_id': coarse_id,
        'fine_to_coarse_abbrev': np.array([tract_abbrev_list[int(i)] for i in coarse_id], dtype=object),
        'fine_to_coarse_full': np.array([tract_full_list[int(i)] for i in coarse_id], dtype=object),
        'ordered_tract_cluster_mapping_dict': ordered_tract_cluster_mapping_dict,
    }
    return helpers


def dump_metadata(args, label_helpers):
    meta = {
        'run_timestamp': args.run_timestamp,
        'fine_label_names': [str(x) for x in label_helpers['fine_label_names']],
        'tract_abbrev_list': [str(x) for x in label_helpers['tract_abbrev_list']],
        'tract_full_list': [str(x) for x in label_helpers['tract_full_list']],
        'other_label_id': int(label_helpers['other_label_id']),
        'fine_to_coarse_id': {str(i): int(v) for i, v in enumerate(label_helpers['fine_to_coarse_id'].tolist())},
        'fine_to_coarse_abbrev': {str(i): str(v) for i, v in enumerate(label_helpers['fine_to_coarse_abbrev'].tolist())},
        'fine_to_coarse_full': {str(i): str(v) for i, v in enumerate(label_helpers['fine_to_coarse_full'].tolist())},
    }
    meta_path = os.path.join(args.meta_dir, 'label_metadata.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta_path


def dump_run_args(args):
    args_dict = {}
    for key, value in vars(args).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            args_dict[key] = value
        elif isinstance(value, (list, tuple)):
            args_dict[key] = list(value)
        else:
            args_dict[key] = str(value)

    args_path = os.path.join(args.meta_dir, 'run_args.json')
    with open(args_path, 'w', encoding='utf-8') as f:
        json.dump(args_dict, f, indent=2, ensure_ascii=False)
    return args_path


def compute_style(n_total, n_context, n_topk, view_mode):
    density = max(1, int(n_context))
    bg_alpha = float(np.clip(0.22 * (220.0 / density) ** 0.45, 0.015, 0.16))
    bg_alpha = 0.6
    bg_linewidth = float(np.clip(0.60 * (220.0 / density) ** 0.35, 0.08, 0.60))
    top_base = float(np.clip(1.10 * (18.0 / max(1, n_topk)) ** 0.15, 0.75, 1.25))
    top_gain = float(np.clip(1.55 * (18.0 / max(1, n_topk)) ** 0.10, 0.95, 1.85))
    query_linewidth = float(np.clip(top_base + top_gain + 0.4, 2.0, 3.2))
    marker_size = float(np.clip(26.0 * (320.0 / max(50, density)) ** 0.18, 9.0, 26.0))
    fig_scale = float(np.clip(1.0 + 0.22 * np.log10(max(n_total, 10)), 1.0, 1.9))
    if view_mode == 'proj':
        fig_w = float(np.clip(12.0 * fig_scale, 12.0, 19.0))
        fig_h = float(np.clip(10.0 * fig_scale, 10.0, 16.0))
    elif view_mode == '3d':
        fig_w = float(np.clip(11.0 * fig_scale, 11.0, 17.0))
        fig_h = float(np.clip(5.5 * fig_scale, 5.5, 9.5))
    else:
        fig_w = float(np.clip(14.5 * fig_scale, 14.5, 24.0))
        fig_h = float(np.clip(10.5 * fig_scale, 10.5, 17.5))
    return {
        'bg_alpha': bg_alpha,
        'bg_linewidth': bg_linewidth,
        'top_base': top_base,
        'top_gain': top_gain,
        'query_linewidth': query_linewidth,
        'marker_size': marker_size,
        'figsize': (fig_w, fig_h),
    }


def _draw_count_from_args(num_candidates, args):
    if num_candidates <= 0:
        return 0
    if args.context_fraction > 0:
        requested = int(math.ceil(num_candidates * float(args.context_fraction)))
    elif args.context_size > 0:
        requested = int(args.context_size)
    else:
        requested = min(max(300, int(round(math.sqrt(num_candidates) * 20))), 1500)
    if args.context_max_draw > 0:
        requested = min(requested, int(args.context_max_draw))
    return max(0, min(num_candidates, requested))


def resolve_context_indices(n, excluded, args, rng):
    excluded = np.asarray(sorted(excluded), dtype=np.int32)
    all_idx = np.arange(n, dtype=np.int32)
    candidates = np.setdiff1d(all_idx, excluded, assume_unique=False)
    info = {'mode': args.context_mode, 'candidate_count': int(len(candidates)), 'draw_count': 0, 'sampled': False}
    if args.context_mode == 'none' or len(candidates) == 0:
        return np.asarray([], dtype=np.int32), info
    if args.context_mode == 'all':
        draw_count = len(candidates)
        if args.context_max_draw > 0 and draw_count > int(args.context_max_draw):
            draw_count = int(args.context_max_draw)
            chosen = np.sort(rng.choice(candidates, size=draw_count, replace=False)).astype(np.int32)
            info['sampled'] = True
        else:
            chosen = candidates
        info['draw_count'] = int(len(chosen))
        return chosen, info
    draw_count = _draw_count_from_args(len(candidates), args)
    if draw_count >= len(candidates):
        chosen = candidates
    else:
        chosen = np.sort(rng.choice(candidates, size=draw_count, replace=False)).astype(np.int32)
        info['sampled'] = True
    info['draw_count'] = int(len(chosen))
    return chosen, info


def set_projection_limits(ax, fibers_for_bounds, dims):
    dim_a, dim_b = dims
    x = fibers_for_bounds[:, :, dim_a].reshape(-1)
    y = fibers_for_bounds[:, :, dim_b].reshape(-1)
    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    x_pad = max((x_max - x_min) * 0.03, 1e-3)
    y_pad = max((y_max - y_min) * 0.03, 1e-3)
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)


def set_3d_limits(ax, fibers_for_bounds):
    mins = fibers_for_bounds.reshape(-1, 3).min(axis=0).astype(np.float64)
    maxs = fibers_for_bounds.reshape(-1, 3).max(axis=0).astype(np.float64)
    center = 0.5 * (mins + maxs)
    extent = np.maximum(maxs - mins, 1e-3)
    radius = 0.52 * float(np.max(extent))
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def normalize_weights(weights):
    if len(weights) == 0:
        return weights
    lo = float(np.min(weights))
    hi = float(np.max(weights))
    if hi - lo < 1e-12:
        return np.ones_like(weights, dtype=np.float32)
    return ((weights - lo) / (hi - lo)).astype(np.float32)


def plot_projection(ax, fiber_bundle, ranked_idx, values_norm, query_idx, dims, title, style, use_global_bounds):
    dim_a, dim_b = dims
    cmap = plt.cm.viridis
    for fiber in fiber_bundle['context']:
        ax.plot(fiber[:, dim_a], fiber[:, dim_b], color='lightgray',
                linewidth=style['bg_linewidth'], alpha=style['bg_alpha'], zorder=1)
    for idx, weight_norm in zip(ranked_idx, values_norm):
        wn = float(weight_norm)
        ax.plot(
            fiber_bundle['all'][idx, :, dim_a], fiber_bundle['all'][idx, :, dim_b],
            color=cmap(wn), linewidth=style['top_base'] + style['top_gain'] * wn, alpha=0.96, zorder=2)
    query = fiber_bundle['all'][query_idx]
    ax.plot(query[:, dim_a], query[:, dim_b], color='black',
            linewidth=style['query_linewidth'], alpha=1.0, zorder=3)
    ax.scatter(query[0, dim_a], query[0, dim_b], s=style['marker_size'], color='red', zorder=4)
    bounds_source = fiber_bundle['all'] if use_global_bounds else fiber_bundle['drawn']
    set_projection_limits(ax, bounds_source, dims)
    ax.set_title(title)
    ax.set_xlabel(['x', 'y', 'z'][dim_a])
    ax.set_ylabel(['x', 'y', 'z'][dim_b])
    ax.set_aspect('equal', adjustable='box')
    ax.grid(False)


def plot_3d(ax, fiber_bundle, ranked_idx, values_norm, query_idx, style, use_global_bounds, elev, azim):
    cmap = plt.cm.viridis
    for fiber in fiber_bundle['context']:
        ax.plot(fiber[:, 0], fiber[:, 1], fiber[:, 2], color='lightgray',
                linewidth=style['bg_linewidth'], alpha=style['bg_alpha'], zorder=1)
    for idx, weight_norm in zip(ranked_idx, values_norm):
        wn = float(weight_norm)
        ax.plot(
            fiber_bundle['all'][idx, :, 0], fiber_bundle['all'][idx, :, 1], fiber_bundle['all'][idx, :, 2],
            color=cmap(wn), linewidth=style['top_base'] + style['top_gain'] * wn, alpha=0.96, zorder=2)
    query = fiber_bundle['all'][query_idx]
    ax.plot(query[:, 0], query[:, 1], query[:, 2], color='black',
            linewidth=style['query_linewidth'], alpha=1.0, zorder=3)
    ax.scatter([query[0, 0]], [query[0, 1]], [query[0, 2]],
               s=style['marker_size'], color='red', depthshade=False, zorder=4)
    bounds_source = fiber_bundle['all'] if use_global_bounds else fiber_bundle['drawn']
    set_3d_limits(ax, bounds_source)
    ax.set_title('3D view')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.view_init(elev=elev, azim=azim)
    ax.grid(False)


def plot_bar(ax, ranked_weight):
    ax.bar(np.arange(1, len(ranked_weight) + 1), ranked_weight)
    ax.set_title('Top-k attention weights')
    ax.set_xlabel('Rank')
    ax.set_ylabel('Attention weight')
    if len(ranked_weight) <= 20:
        ax.set_xticks(np.arange(1, len(ranked_weight) + 1))


def create_figure(args, style, fiber_bundle, ranked_idx, ranked_weight, ranked_weight_norm, query_idx):
    if args.view_mode == 'proj':
        fig, axes = plt.subplots(2, 2, figsize=style['figsize'], dpi=args.dpi)
        axes = axes.ravel()
        plot_projection(axes[0], fiber_bundle, ranked_idx, ranked_weight_norm, query_idx,
                        (0, 1), 'XY projection', style, args.use_global_bounds)
        plot_projection(axes[1], fiber_bundle, ranked_idx, ranked_weight_norm, query_idx,
                        (0, 2), 'XZ projection', style, args.use_global_bounds)
        plot_projection(axes[2], fiber_bundle, ranked_idx, ranked_weight_norm, query_idx,
                        (1, 2), 'YZ projection', style, args.use_global_bounds)
        plot_bar(axes[3], ranked_weight)
        return fig

    if args.view_mode == '3d':
        fig = plt.figure(figsize=style['figsize'], dpi=args.dpi)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0])
        ax_3d = fig.add_subplot(gs[0, 0], projection='3d')
        ax_bar = fig.add_subplot(gs[0, 1])
        plot_3d(ax_3d, fiber_bundle, ranked_idx, ranked_weight_norm, query_idx,
                style, args.use_global_bounds, args.elev, args.azim)
        plot_bar(ax_bar, ranked_weight)
        return fig

    fig = plt.figure(figsize=style['figsize'], dpi=args.dpi)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05])
    ax_xy = fig.add_subplot(gs[0, 0])
    ax_xz = fig.add_subplot(gs[0, 1])
    ax_yz = fig.add_subplot(gs[0, 2])
    ax_3d = fig.add_subplot(gs[1, 0:2], projection='3d')
    ax_bar = fig.add_subplot(gs[1, 2])

    plot_projection(ax_xy, fiber_bundle, ranked_idx, ranked_weight_norm, query_idx,
                    (0, 1), 'XY projection', style, args.use_global_bounds)
    plot_projection(ax_xz, fiber_bundle, ranked_idx, ranked_weight_norm, query_idx,
                    (0, 2), 'XZ projection', style, args.use_global_bounds)
    plot_projection(ax_yz, fiber_bundle, ranked_idx, ranked_weight_norm, query_idx,
                    (1, 2), 'YZ projection', style, args.use_global_bounds)
    plot_3d(ax_3d, fiber_bundle, ranked_idx, ranked_weight_norm, query_idx,
            style, args.use_global_bounds, args.elev, args.azim)
    plot_bar(ax_bar, ranked_weight)
    return fig


def aggregate_topk_by_tract(ranked_idx, ranked_weight, coarse_id, coarse_abbrev, coarse_full):
    stats = {}
    for idx, weight in zip(ranked_idx.tolist(), ranked_weight.tolist()):
        key = int(coarse_id[idx])
        if key not in stats:
            stats[key] = {
                'coarse_id': key,
                'tract_abbrev': str(coarse_abbrev[idx]),
                'tract_full_name': str(coarse_full[idx]),
                'count': 0,
                'weight_sum': 0.0,
                'weight_max': -np.inf,
            }
        stats[key]['count'] += 1
        stats[key]['weight_sum'] += float(weight)
        stats[key]['weight_max'] = max(stats[key]['weight_max'], float(weight))
    rows = list(stats.values())
    rows.sort(key=lambda x: (-x['weight_sum'], -x['count'], x['coarse_id']))
    return rows


def normalize_name_token(x):
    return str(x).strip().lower().replace('_', ' ').replace('-', ' ')


def resolve_preferred_tract_ids(args, label_helpers):
    tract_abbrev_list = [str(x) for x in label_helpers['tract_abbrev_list']]
    tract_full_list = [str(x) for x in label_helpers['tract_full_list']]
    other_id = int(label_helpers['other_label_id'])

    alias_to_id = {}
    for i, (abbrev, full_name) in enumerate(zip(tract_abbrev_list, tract_full_list)):
        alias_to_id[normalize_name_token(abbrev)] = i
        alias_to_id[normalize_name_token(full_name)] = i

    preferred = []
    missing = []
    for token in (args.tract_whitelist or []):
        key = normalize_name_token(token)
        if key in alias_to_id:
            idx = int(alias_to_id[key])
            if idx != other_id and idx not in preferred:
                preferred.append(idx)
        else:
            missing.append(str(token))
    return preferred, missing


def summarize_preferred_tracts(preferred_ids, label_helpers):
    return [str(label_helpers['tract_abbrev_list'][i]) for i in preferred_ids]


def choose_query_indices(coarse_id, other_label_id, args, rng, preferred_tract_ids=None):
    valid_mask = np.ones_like(coarse_id, dtype=bool)
    if args.exclude_other:
        valid_mask &= (coarse_id != int(other_label_id))
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        return []

    max_n = max(1, int(args.max_examples_per_subject))
    if args.random_examples_per_subject:
        target_n = int(rng.integers(1, max_n + 1))
    else:
        target_n = max_n
    target_n = min(target_n, len(valid_idx))

    if args.query_selection == 'random_streamline':
        chosen = rng.choice(valid_idx, size=target_n, replace=False)
        return [int(x) for x in chosen.tolist()]

    present_tracts = np.unique(coarse_id[valid_idx]).tolist()
    preferred_tract_ids = [int(x) for x in (preferred_tract_ids or []) if int(x) in present_tracts]
    nonpreferred_tracts = [int(x) for x in present_tracts if int(x) not in preferred_tract_ids]
    rng.shuffle(nonpreferred_tracts)
    rng.shuffle(preferred_tract_ids)

    if args.query_selection == 'preferred_tract':
        ordered_tracts = list(preferred_tract_ids)
        if args.allow_fallback_random_tracts:
            ordered_tracts.extend(nonpreferred_tracts)
    else:  # random_tract
        ordered_tracts = list(preferred_tract_ids) + nonpreferred_tracts if preferred_tract_ids else nonpreferred_tracts
        rng.shuffle(ordered_tracts)

    chosen_queries = []
    used_streamlines = set()
    per_tract_limit = max(1, int(args.examples_per_tract))

    for tract_id in ordered_tracts:
        tract_candidates = np.where((coarse_id == int(tract_id)) & valid_mask)[0]
        if len(tract_candidates) == 0:
            continue
        n_take = min(per_tract_limit, len(tract_candidates), target_n - len(chosen_queries))
        if n_take <= 0:
            break
        if n_take == len(tract_candidates):
            picked = tract_candidates
        else:
            picked = rng.choice(tract_candidates, size=n_take, replace=False)
        for q in picked.tolist():
            q = int(q)
            if q in used_streamlines:
                continue
            chosen_queries.append(q)
            used_streamlines.add(q)
            if len(chosen_queries) >= target_n:
                break
        if len(chosen_queries) >= target_n:
            break

    if len(chosen_queries) < target_n:
        remaining = [int(x) for x in valid_idx.tolist() if int(x) not in used_streamlines]
        if remaining:
            extra_n = min(target_n - len(chosen_queries), len(remaining))
            extra = rng.choice(np.array(remaining, dtype=np.int32), size=extra_n, replace=False)
            chosen_queries.extend([int(x) for x in extra.tolist()])
    return chosen_queries


def rank_attention_row(attn_mat, query_idx, topk):
    weights = attn_mat[query_idx].astype(np.float32).copy()
    weights[query_idx] = -np.inf
    k = min(int(topk), max(attn_mat.shape[0] - 1, 1))
    order = np.argsort(-weights)[:k]
    return order.astype(np.int32), weights[order].astype(np.float32)


def run_subject_forward(data, net, device, label_helpers, extractor, args):
    points, label, subject_id = data
    assert subject_id.max() == subject_id.min(), 'Each batch must contain exactly one subject.'
    subject_id = int(subject_id[0].item())

    fine_id = label[:, 0].detach().cpu().numpy().astype(np.int32)
    coarse_id = label_helpers['fine_to_coarse_id'][fine_id]
    fine_name = np.array([label_helpers['fine_label_names'][int(i)] for i in fine_id], dtype=object)
    coarse_abbrev = label_helpers['fine_to_coarse_abbrev'][fine_id]
    coarse_full = label_helpers['fine_to_coarse_full'][fine_id]
    points_xyz = points.detach().cpu().numpy().astype(np.float32)
    points_model = points.transpose(2, 1).to(device)

    net = net.eval()
    extractor.clear()
    with torch.no_grad():
        streamline_tokens = net.model.streamline_encoder(points_model)
        _ = net.model.feat_encoder(streamline_tokens)
    attn_avg, attn_heads = extractor.get_numpy()
    if attn_avg is None:
        raise RuntimeError('Attention extractor did not capture any weights for subject {}.'.format(subject_id))

    if args.attn_source == 'avg':
        attn_used = attn_avg
        attn_tag = 'avg'
    else:
        if attn_heads is None:
            raise RuntimeError('Requested head attention, but headwise weights are unavailable.')
        if not (0 <= int(args.head_idx) < attn_heads.shape[0]):
            raise ValueError('head_idx={} out of range [0, {}).'.format(args.head_idx, attn_heads.shape[0]))
        attn_used = attn_heads[int(args.head_idx)]
        attn_tag = f'head{int(args.head_idx):02d}'

    return {
        'subject_id': subject_id,
        'points_xyz': points_xyz,
        'fine_id': fine_id,
        'fine_name': fine_name,
        'coarse_id': coarse_id.astype(np.int32),
        'coarse_abbrev': np.array(coarse_abbrev, dtype=object),
        'coarse_full': np.array(coarse_full, dtype=object),
        'attn': attn_used.astype(np.float32),
        'attn_tag': attn_tag,
    }


def build_query_export_dir(args, split_name, subject_id, aug_idx, example_idx, query_idx, attn_tag):
    folder_name = (
        f"ex{example_idx:03d}_{split_name}_subject{subject_id:05d}_"
        f"aug{aug_idx:02d}_q{query_idx:05d}_{attn_tag}"
    )
    query_dir = os.path.join(args.query_root_dir, folder_name)
    makepath(query_dir)
    return query_dir, folder_name


def build_query_payload(subject_pack, split_name, aug_idx, query_idx, ranked_idx, ranked_weight):
    fibers = subject_pack['points_xyz']
    fine_id = subject_pack['fine_id']
    fine_name = subject_pack['fine_name']
    coarse_id = subject_pack['coarse_id']
    coarse_abbrev = subject_pack['coarse_abbrev']
    coarse_full = subject_pack['coarse_full']
    attn = subject_pack['attn']

    all_indices = np.arange(fibers.shape[0], dtype=np.int32)
    nonself_mask = (all_indices != int(query_idx))
    attention_row_full = attn[int(query_idx)].astype(np.float32).copy()

    payload = {
        'split': str(split_name),
        'subject_id': int(subject_pack['subject_id']),
        'aug_idx': int(aug_idx),
        'attn_tag': str(subject_pack['attn_tag']),

        # Required by your request
        'points_xyz_all_streamlines': fibers.astype(np.float32),                    # [N, P, 3]
        'query_streamline_idx': int(query_idx),
        'attention_target_indices_nonself': all_indices[nonself_mask].astype(np.int32),
        'attention_weights_nonself': attention_row_full[nonself_mask].astype(np.float32),
        'tract_labels': {
            'fine_label_id': fine_id.astype(np.int32),
            'fine_label_name': np.array(fine_name, dtype=object),
            'coarse_label_id': coarse_id.astype(np.int32),
            'coarse_label_abbrev': np.array(coarse_abbrev, dtype=object),
            'coarse_label_full': np.array(coarse_full, dtype=object),
        },

        # Extra convenience fields
        'attention_weights_full_row': attention_row_full.astype(np.float32),
        'topk_indices': ranked_idx.astype(np.int32),
        'topk_attention_weights': ranked_weight.astype(np.float32),
        'query_fine_label_id': int(fine_id[query_idx]),
        'query_fine_label_name': str(fine_name[query_idx]),
        'query_coarse_label_id': int(coarse_id[query_idx]),
        'query_coarse_label_abbrev': str(coarse_abbrev[query_idx]),
        'query_coarse_label_full': str(coarse_full[query_idx]),
    }
    return payload


def export_one_example(subject_pack, split_name, aug_idx, example_idx, query_idx, args, rng):
    fibers = subject_pack['points_xyz']
    fine_id = subject_pack['fine_id']
    fine_name = subject_pack['fine_name']
    coarse_id = subject_pack['coarse_id']
    coarse_abbrev = subject_pack['coarse_abbrev']
    coarse_full = subject_pack['coarse_full']
    attn = subject_pack['attn']

    ranked_idx, ranked_weight = rank_attention_row(attn, query_idx, args.topk)
    ranked_weight_norm = normalize_weights(ranked_weight)

    excluded = set(ranked_idx.tolist() + [int(query_idx)])
    context_idx, context_info = resolve_context_indices(fibers.shape[0], excluded, args, rng)
    context_fibers = fibers[context_idx] if len(context_idx) > 0 else np.zeros((0, fibers.shape[1], 3), dtype=np.float32)

    drawn_idx = np.unique(np.concatenate([
        np.asarray([query_idx], dtype=np.int32),
        ranked_idx.astype(np.int32),
        context_idx.astype(np.int32),
    ]))
    drawn_fibers = fibers[drawn_idx]
    style = compute_style(fibers.shape[0], len(context_idx), len(ranked_idx), args.view_mode)
    fiber_bundle = {'all': fibers, 'context': context_fibers, 'drawn': drawn_fibers}

    tract_rows = aggregate_topk_by_tract(ranked_idx, ranked_weight, coarse_id, coarse_abbrev, coarse_full)
    top_tracts_text = ', '.join([f"{row['tract_full_name']} ({row['tract_abbrev']}: {row['count']})" for row in tract_rows[:3]]) if tract_rows else 'None'

    subject_id = int(subject_pack['subject_id'])
    query_dir, folder_name = build_query_export_dir(
        args=args,
        split_name=split_name,
        subject_id=subject_id,
        aug_idx=aug_idx,
        example_idx=example_idx,
        query_idx=query_idx,
        attn_tag=subject_pack['attn_tag'],
    )

    # f"fine={int(fine_id[query_idx])}: {str(fine_name[query_idx])}\n"
    fig = create_figure(args, style, fiber_bundle, ranked_idx, ranked_weight, ranked_weight_norm, query_idx)
    fig.suptitle(
        f"{subject_pack['attn_tag']} | split: {split_name} | subject id={subject_id} | augmentation index={aug_idx} | query streamline index={query_idx}\n"
        f"query tract: {str(coarse_full[query_idx])} ({str(coarse_abbrev[query_idx])})"
        f"top responding tracts: {top_tracts_text}",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])

    fig_paths = []
    for fmt in args.save_formats:
        fig_path = os.path.join(query_dir, f'attention_example.{fmt}')
        fig.savefig(fig_path, dpi=args.dpi if fmt != 'svg' else None, bbox_inches='tight')
        fig_paths.append(fig_path)
    plt.close(fig)

    payload = build_query_payload(
        subject_pack=subject_pack,
        split_name=split_name,
        aug_idx=aug_idx,
        query_idx=query_idx,
        ranked_idx=ranked_idx,
        ranked_weight=ranked_weight,
    )
    payload_path = os.path.join(query_dir, 'attention_payload.npy')
    np.save(payload_path, payload, allow_pickle=True)

    summary = {
        'folder_name': folder_name,
        'split': split_name,
        'subject_id': subject_id,
        'aug_idx': int(aug_idx),
        'example_idx': int(example_idx),
        'query_idx': int(query_idx),
        'query_fine_id': int(fine_id[query_idx]),
        'query_fine_name': str(fine_name[query_idx]),
        'query_coarse_id': int(coarse_id[query_idx]),
        'query_coarse_abbrev': str(coarse_abbrev[query_idx]),
        'query_coarse_full': str(coarse_full[query_idx]),
        'attn_tag': subject_pack['attn_tag'],
        'topk': int(args.topk),
        'context_mode': args.context_mode,
        'context_drawn': int(len(context_idx)),
        'context_candidate_count': int(context_info['candidate_count']),
        'query_dir': query_dir,
        'payload_path': payload_path,
        'fig_paths': fig_paths,
        'top_tracts': tract_rows[:5],
    }

    summary_path = os.path.join(query_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    summary['summary_path'] = summary_path
    return summary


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
    args = prepare_output_paths(args)

    fix_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    logger = create_logger(args.out_log_path)
    logger.info('=' * 70)
    logger.info(args)
    logger.info('=' * 70)

    run_args_path = dump_run_args(args)
    logger.info('Saved run args to {}'.format(run_args_path))

    loaders, fine_label_names, num_classes = load_export_loaders(args, logger)
    label_helpers = build_label_helpers(fine_label_names)
    preferred_tract_ids, missing_tract_tokens = resolve_preferred_tract_ids(args, label_helpers)

    logger.info('Preferred tract whitelist (resolved): {}'.format(
        ', '.join(summarize_preferred_tracts(preferred_tract_ids, label_helpers)) if preferred_tract_ids else 'None'
    ))
    if missing_tract_tokens:
        logger.info('Unrecognized tract whitelist tokens: {}'.format(', '.join(missing_tract_tokens)))

    meta_path = dump_metadata(args, label_helpers)
    logger.info('Saved label metadata to {}'.format(meta_path))

    args.weight_path = os.path.join(args.out_path, 'best_{}_{}_model.pth'.format(args.weight_prefix, args.best_metric))
    logger.info('Load best {} {} model from {}'.format(args.weight_prefix, args.best_metric, args.weight_path))
    net = load_model(args, num_classes, device, test=True)

    extractor = FinalAttentionExtractor(net, logger=logger)
    extractor.install()

    subject_aug_counter = defaultdict(int)
    processed_subjects_by_split = defaultdict(int)
    exported_examples = []
    allowed_subject_ids = set(int(x) for x in args.subject_ids) if args.subject_ids else None
    time_start = time.time()

    try:
        with torch.no_grad():
            for split_name, loader in loaders:
                logger.info('Scan split: {}'.format(split_name))
                if len(exported_examples) >= int(args.num_examples):
                    break

                for batch_idx, data in enumerate(loader):
                    subject_id_tensor = data[-1]
                    current_subject_id = int(subject_id_tensor[0].item())

                    if allowed_subject_ids is not None and current_subject_id not in allowed_subject_ids:
                        continue

                    if args.max_subjects_per_split > 0 and processed_subjects_by_split[split_name] >= int(args.max_subjects_per_split):
                        logger.info('Reached max_subjects_per_split={} for {}.'.format(args.max_subjects_per_split, split_name))
                        break

                    subject_pack = run_subject_forward(data, net, device, label_helpers, extractor, args)
                    subject_id = int(subject_pack['subject_id'])
                    aug_idx = subject_aug_counter[(split_name, subject_id)]
                    subject_aug_counter[(split_name, subject_id)] += 1
                    processed_subjects_by_split[split_name] += 1

                    query_indices = choose_query_indices(
                        subject_pack['coarse_id'],
                        label_helpers['other_label_id'],
                        args,
                        rng,
                        preferred_tract_ids=preferred_tract_ids,
                    )

                    if not query_indices:
                        logger.info('[{}] subject={} aug={} has no valid query streamline among preferred/random candidate tracts.'.format(
                            split_name, subject_id, aug_idx
                        ))
                        del subject_pack
                        continue

                    logger.info('[{}] subject={} aug={} -> {} query examples'.format(
                        split_name, subject_id, aug_idx, len(query_indices)
                    ))

                    for query_idx in query_indices:
                        if len(exported_examples) >= int(args.num_examples):
                            break

                        record = export_one_example(
                            subject_pack=subject_pack,
                            split_name=split_name,
                            aug_idx=aug_idx,
                            example_idx=len(exported_examples),
                            query_idx=int(query_idx),
                            args=args,
                            rng=rng,
                        )
                        exported_examples.append(record)

                        logger.info(
                            'Saved example {:03d}: split={} subject={} aug={} q={} tract={} -> {}'.format(
                                len(exported_examples) - 1,
                                split_name,
                                record['subject_id'],
                                record['aug_idx'],
                                record['query_idx'],
                                record['query_coarse_abbrev'],
                                record['query_dir'],
                            )
                        )

                    del subject_pack
                    if len(exported_examples) >= int(args.num_examples):
                        break
    finally:
        extractor.remove()

    if args.save_manifest_json:
        manifest_path = os.path.join(args.meta_dir, 'attention_examples_manifest.json')
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(exported_examples, f, indent=2, ensure_ascii=False)
        logger.info('Saved manifest to {}'.format(manifest_path))

    time_end = time.time()
    logger.info('Exported {} qualitative attention examples.'.format(len(exported_examples)))
    logger.info('Run folder: {}'.format(args.out_log_path))
    logger.info('Query folders root: {}'.format(args.query_root_dir))
    logger.info('Total processing time: {:.2f}s'.format(time_end - time_start))
