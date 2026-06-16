#!/usr/bin/env python3
"""
Visualize subject-level streamline embeddings with t-SNE and produce
quantitative statistics suitable for manuscript writing.

This version is intentionally simplified:
1. t-SNE only (UMAP removed).
2. Supports label levels: fine, coarse, representative_fine43.
3. Supports optional regex-based class filtering after label-level selection.
4. Saves 2D figures, coordinate CSVs, and quantitative analysis outputs.

Typical usage for four separate runs:
  1) all classes                -> no --subset_regex
  2) all CC*                    -> --subset_regex '^CC[0-9]+$'
  3) all superficial-*          -> --subset_regex '^superficial-.*'
  4) all CC* and superficial-*  -> --subset_regex '^(CC[0-9]+|superficial-.*)$'
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)


# -----------------------------
# CLI
# -----------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Visualize subject embeddings with t-SNE and compute quantitative statistics.'
    )
    p.add_argument('--input', type=str, required=True,
                   help='Path to a subject .npz file or a directory containing subject .npz files.')
    p.add_argument('--subject_id', type=int, default=None)
    p.add_argument('--split', type=str, default=None, choices=['train', 'val', 'test'])
    p.add_argument('--aug_idx', type=int, default=None)
    p.add_argument('--save_dir', type=str, default=None)
    p.add_argument('--label_json', type=str, default=None,
                   help='Optional explicit path to label_metadata.json.')

    p.add_argument('--label_level', type=str, default='coarse',
                   choices=['fine', 'coarse', 'representative_fine43'])
    p.add_argument('--representative_policy', type=str, default='most_frequent',
                   choices=['most_frequent', 'smallest_fine_id'])
    p.add_argument('--exclude_other', action='store_true',
                   help='Exclude label "Other" after label-level selection.')

    p.add_argument('--subset_regex', type=str, default=None,
                   help='Optional regex applied after label-level selection. '
                        'For representative_fine43, it matches tract abbreviation and full name.')
    p.add_argument('--subset_tag', type=str, default=None,
                   help='Optional short suffix added to output filenames.')

    p.add_argument('--method', type=str, default='tsne', choices=['tsne', 'none'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--normalize_l2', action='store_true',
                   help='L2-normalize embeddings before visualization/analysis.')
    p.add_argument('--pca_dim', type=int, default=0,
                   help='Optional PCA dimension before t-SNE only. 0 means disabled.')

    p.add_argument('--tsne_perplexity', type=float, default=30.0)
    p.add_argument('--tsne_learning_rate', type=float, default=200.0)

    p.add_argument('--point_size', type=float, default=8.0)
    p.add_argument('--alpha', type=float, default=0.70)
    p.add_argument('--show_legend', action='store_true')
    p.add_argument('--save_formats', nargs='+', default=['png', 'svg'], choices=['png', 'svg', 'pdf'])
    p.add_argument('--legend_cols', type=int, default=1)
    p.add_argument('--title_prefix', type=str, default='')

    p.add_argument('--run_quant_analysis', action='store_true')
    p.add_argument('--sample_size_for_scores', type=int, default=2000,
                   help='Max number of points used for expensive score computations such as silhouette.')
    p.add_argument('--silhouette_permutations', type=int, default=1000)
    p.add_argument('--knn_values', type=int, nargs='+', default=[5, 10, 15])
    p.add_argument('--knn_permutations', type=int, default=2000)
    p.add_argument('--family_permutations', type=int, default=5000)
    p.add_argument('--trustworthiness_k', type=int, default=15)
    return p.parse_args()


# -----------------------------
# I/O helpers
# -----------------------------

def find_subject_file(args) -> str:
    if os.path.isfile(args.input):
        return args.input
    if args.subject_id is None or args.split is None or args.aug_idx is None:
        raise ValueError('When --input is a directory, --subject_id, --split and --aug_idx are required.')
    pattern = os.path.join(args.input, f'*_{args.split}_subject{args.subject_id:05d}_aug{args.aug_idx:02d}.npz')
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f'No subject file matched: {pattern}')
    if len(matches) > 1:
        print(f'[Info] Multiple matches found, using first: {matches[0]}')
    return matches[0]


def safe_load_npz(path: str) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def candidate_meta_paths(subject_file: str, explicit_path: Optional[str]) -> List[str]:
    paths: List[str] = []
    if explicit_path:
        paths.append(explicit_path)
    subj_dir = os.path.dirname(subject_file)
    parent_dir = os.path.dirname(subj_dir)
    paths.extend([
        os.path.join(parent_dir, 'meta', 'label_metadata.json'),
        os.path.join(subj_dir, 'meta', 'label_metadata.json'),
        os.path.join(subj_dir, 'label_metadata.json'),
    ])
    return paths


def load_label_metadata(subject_file: str, explicit_path: Optional[str]) -> Tuple[Optional[dict], Optional[str]]:
    for path in candidate_meta_paths(subject_file, explicit_path):
        if path and os.path.isfile(path):
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f), path
    return None, None


# -----------------------------
# Embedding preprocessing
# -----------------------------

def maybe_l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-12)
    return x / norm


def maybe_apply_pca(x: np.ndarray, pca_dim: int, seed: int) -> Tuple[np.ndarray, str]:
    if pca_dim <= 0 or pca_dim >= x.shape[1]:
        return x, 'none'
    from sklearn.decomposition import PCA
    pca = PCA(n_components=pca_dim, random_state=seed)
    return pca.fit_transform(x), f'pca{pca_dim}'


def run_tsne(x: np.ndarray, args) -> np.ndarray:
    n = x.shape[0]
    perplexity = min(args.tsne_perplexity, max(5.0, (n - 1) / 3.0))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate=args.tsne_learning_rate,
        random_state=args.seed,
        init='pca',
    )
    return tsne.fit_transform(x)


# -----------------------------
# Label helpers
# -----------------------------

def _dict_or_list_to_list(v, length_hint: Optional[int] = None) -> Optional[List[str]]:
    if v is None:
        return None
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, dict):
        items = sorted((int(k), str(val)) for k, val in v.items())
        if not items:
            return []
        max_idx = items[-1][0]
        L = [''] * (max(length_hint or 0, max_idx + 1))
        for k, val in items:
            L[k] = val
        return L
    return None


def get_fine_label_names(meta: Optional[dict], data: Dict[str, np.ndarray], num_fine: int) -> List[str]:
    if 'fine_label_name' in data:
        arr = np.asarray(data['fine_label_name'])
        if arr.ndim == 1:
            lookup = [''] * num_fine
            fine_ids = np.asarray(data['fine_label_id']).astype(np.int32)
            for fid, name in zip(fine_ids.tolist(), arr.tolist()):
                if 0 <= fid < num_fine and lookup[fid] == '':
                    lookup[fid] = str(name)
            for i in range(num_fine):
                if lookup[i] == '':
                    lookup[i] = f'fine_{i:04d}'
            return lookup
    candidates = []
    if meta is not None:
        candidates.extend([
            meta.get('fine_label_names'),
            meta.get('fine_id_to_name'),
            meta.get('fine_label_id_to_name'),
        ])
    for cand in candidates:
        table = _dict_or_list_to_list(cand, length_hint=num_fine)
        if table is not None and len(table) >= num_fine:
            return table[:num_fine]
    return [f'fine_{i:04d}' for i in range(num_fine)]


def get_tract_names_from_meta(meta: Optional[dict]) -> Optional[List[str]]:
    if meta is None:
        return None
    for key in ['tract_names', 'tract_name_list', 'tract_name_lst']:
        val = meta.get(key)
        if isinstance(val, list) and len(val) > 0:
            return [str(x) for x in val]
    return None


def import_official_mapping_helpers():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    tries = [
        ('utils.funcs', 'obtain_TractClusterMapping', 'cluster2tract_label', 'obtain_TractFullName'),
        ('funcs', 'obtain_TractClusterMapping', 'cluster2tract_label', 'obtain_TractFullName'),
    ]
    for mod_name, f1, f2, f3 in tries:
        try:
            mod = __import__(mod_name, fromlist=[f1, f2, f3])
            return getattr(mod, f1), getattr(mod, f2), getattr(mod, f3)
        except Exception:
            continue
    return None, None, None


def build_official_tract_info(meta: Optional[dict], max_fine_id: int) -> Tuple[List[str], List[str], np.ndarray, int]:
    obtain_mapping, cluster2tract_label, obtain_full_names = import_official_mapping_helpers()
    if obtain_mapping is not None:
        mapping = obtain_mapping()
        full_name_dict = obtain_full_names()
        tract_abbrev = list(full_name_dict.keys())
        tract_full_names = list(full_name_dict.values())
        fine_ids = np.arange(max_fine_id + 1, dtype=np.int32)
        fine_to_coarse = np.asarray(cluster2tract_label(fine_ids.copy(), mapping, output_lst=False)).reshape(-1)
        other_id = len(tract_full_names)
        return tract_abbrev, tract_full_names, fine_to_coarse, other_id

    if meta is None:
        raise ValueError('Could not import official mapping helpers from funcs.py and no label metadata was provided.')
    tract_full_names = get_tract_names_from_meta(meta)
    if tract_full_names is None:
        raise ValueError('Could not determine tract names from metadata.')
    fine_to_coarse_id = meta.get('fine_to_coarse_id')
    if fine_to_coarse_id is None:
        raise ValueError('Metadata is missing fine_to_coarse_id, and official funcs.py was not importable.')
    if isinstance(fine_to_coarse_id, dict):
        fine_to_coarse = np.full(max_fine_id + 1, -1, dtype=np.int32)
        for k, v in fine_to_coarse_id.items():
            fine_to_coarse[int(k)] = int(v)
    else:
        fine_to_coarse = np.asarray(fine_to_coarse_id, dtype=np.int32).reshape(-1)
        if len(fine_to_coarse) < max_fine_id + 1:
            raise ValueError('Metadata fine_to_coarse_id is shorter than required.')
    tract_abbrev = [f'tract_{i:02d}' for i in range(len(tract_full_names))]
    other_id = len(tract_full_names)
    return tract_abbrev, tract_full_names, fine_to_coarse[:max_fine_id + 1], other_id


def get_coarse_labels(data: Dict[str, np.ndarray], meta: Optional[dict]) -> Tuple[np.ndarray, np.ndarray, int]:
    coarse_ids = np.asarray(data['coarse_label_id']).astype(np.int32)

    if 'coarse_label_name' in data:
        coarse_names = np.asarray(data['coarse_label_name']).astype(object)
        unique_ids = np.unique(coarse_ids)
        other_id = -1
        for uid in unique_ids.tolist():
            name = str(coarse_names[np.where(coarse_ids == uid)[0][0]])
            if name.strip().lower() == 'other':
                other_id = int(uid)
                break
        return coarse_ids, coarse_names, other_id

    max_fine = int(np.max(np.asarray(data['fine_label_id']).astype(np.int32)))
    _, tract_full_names, _, other_id = build_official_tract_info(meta, max_fine)
    coarse_names = np.empty(coarse_ids.shape[0], dtype=object)
    for i, cid in enumerate(coarse_ids.tolist()):
        if 0 <= cid < len(tract_full_names):
            coarse_names[i] = tract_full_names[cid]
        elif cid == other_id:
            coarse_names[i] = 'Other'
        else:
            coarse_names[i] = f'Unknown({cid})'
    return coarse_ids, coarse_names, other_id


def choose_representative_fine_classes(
    fine_ids_subject: np.ndarray,
    tract_abbrev: Sequence[str],
    tract_full_names: Sequence[str],
    fine_to_coarse: np.ndarray,
    other_id: int,
    policy: str,
) -> Tuple[Dict[int, int], List[Tuple[int, str, str]]]:
    chosen: Dict[int, int] = {}
    missing: List[Tuple[int, str, str]] = []
    for tract_id, (abbr, full_name) in enumerate(zip(tract_abbrev, tract_full_names)):
        if tract_id == other_id:
            continue
        candidate_fine_ids = np.where(fine_to_coarse == tract_id)[0].astype(np.int32)
        present = np.intersect1d(candidate_fine_ids, np.unique(fine_ids_subject), assume_unique=False)
        if len(present) == 0:
            missing.append((tract_id, abbr, full_name))
            continue
        if policy == 'smallest_fine_id':
            chosen[tract_id] = int(np.min(present))
        else:
            counts = [(int(np.sum(fine_ids_subject == fid)), int(fid)) for fid in present.tolist()]
            counts.sort(key=lambda x: (-x[0], x[1]))
            chosen[tract_id] = counts[0][1]
    return chosen, missing


def build_visualization_subset(
    data: Dict[str, np.ndarray],
    meta: Optional[dict],
    label_level: str,
    representative_policy: str,
    exclude_other: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[object]], List[Tuple[int, str, str]], int]:
    fine_ids = np.asarray(data['fine_label_id']).astype(np.int32)
    max_fine = int(np.max(fine_ids))
    fine_names_lookup = get_fine_label_names(meta, data, max_fine + 1)

    if label_level == 'fine':
        vis_ids = fine_ids.copy()
        vis_names = np.asarray([fine_names_lookup[i] for i in fine_ids], dtype=object)
        mask = np.ones(len(fine_ids), dtype=bool)
        other_id = -1
        if exclude_other:
            lowered = np.char.lower(vis_names.astype(str))
            mask &= lowered != 'other'
        return mask, vis_ids[mask], vis_names[mask], [], [], other_id

    if label_level == 'coarse':
        coarse_ids, coarse_names, other_id = get_coarse_labels(data, meta)
        mask = coarse_ids >= 0
        if exclude_other and other_id >= 0:
            mask &= coarse_ids != other_id
        return mask, coarse_ids[mask].copy(), coarse_names[mask].copy(), [], [], other_id

    tract_abbrev, tract_full_names, fine_to_coarse, other_id = build_official_tract_info(meta, max_fine)
    chosen, missing = choose_representative_fine_classes(
        fine_ids, tract_abbrev, tract_full_names, fine_to_coarse, other_id, representative_policy
    )
    selected_fine_ids = np.asarray(sorted(chosen.values()), dtype=np.int32)
    if selected_fine_ids.size == 0:
        raise RuntimeError('No representative fine classes were selected for this subject.')

    mask = np.isin(fine_ids, selected_fine_ids)
    selected_fine_to_tract = {fid: tid for tid, fid in chosen.items()}
    vis_fine_ids = fine_ids[mask]
    vis_ids = np.asarray([selected_fine_to_tract[int(fid)] for fid in vis_fine_ids], dtype=np.int32)
    vis_names = np.asarray([tract_full_names[int(tid)] for tid in vis_ids], dtype=object)

    if exclude_other and other_id >= 0:
        keep = vis_ids != other_id
        original_mask_idx = np.where(mask)[0]
        new_mask = np.zeros_like(mask)
        new_mask[original_mask_idx[keep]] = True
        mask = new_mask
        vis_ids = vis_ids[keep]
        vis_names = vis_names[keep]

    selection_rows: List[List[object]] = []
    for tract_id, (abbr, full_name) in enumerate(zip(tract_abbrev, tract_full_names)):
        fid = chosen.get(tract_id, None)
        if fid is None:
            selection_rows.append([tract_id, abbr, full_name, '', '', 0])
        else:
            selection_rows.append([
                tract_id,
                abbr,
                full_name,
                int(fid),
                fine_names_lookup[int(fid)],
                int(np.sum(fine_ids == fid)),
            ])
    return mask, vis_ids, vis_names, selection_rows, missing, other_id


def sanitize_tag(s: str) -> str:
    s = re.sub(r'[^A-Za-z0-9._-]+', '_', str(s).strip())
    s = s.strip('_')
    return s if s else 'subset'


def apply_subset_regex(
    global_mask: np.ndarray,
    label_id_raw: np.ndarray,
    label_name_raw: np.ndarray,
    selection_rows: List[List[object]],
    label_level: str,
    subset_regex: Optional[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[object]], Optional[str]]:
    if not subset_regex:
        return global_mask, label_id_raw, label_name_raw, selection_rows, None

    pat = re.compile(subset_regex, flags=re.IGNORECASE)
    allowed_old_ids = set()

    if label_level == 'representative_fine43':
        kept_rows: List[List[object]] = []
        for row in selection_rows:
            tract_id, tract_abbrev, tract_full_name, rep_fine_id, rep_fine_name, num_streamlines = row
            if rep_fine_id == '':
                continue

            matched = (
                pat.search(str(tract_abbrev)) is not None or
                pat.search(str(tract_full_name)) is not None or
                pat.search(str(rep_fine_name)) is not None
            )

            if matched:
                allowed_old_ids.add(int(tract_id))
                kept_rows.append(row)

        selection_rows = kept_rows
    else:
        for old_id in np.unique(label_id_raw):
            idx0 = np.where(label_id_raw == old_id)[0][0]
            if pat.search(str(label_name_raw[idx0])):
                allowed_old_ids.add(int(old_id))

    if not allowed_old_ids:
        unique_names = sorted(set(str(x) for x in np.unique(label_name_raw).tolist()))
        preview = ', '.join(unique_names[:20])
        raise RuntimeError(
            f'No labels matched --subset_regex={subset_regex!r}. '
            f'Available labels include: {preview}'
        )

    local_keep = np.isin(label_id_raw, sorted(allowed_old_ids))

    selected_global_idx = np.where(global_mask)[0]
    new_global_mask = np.zeros_like(global_mask, dtype=bool)
    new_global_mask[selected_global_idx[local_keep]] = True

    return (
        new_global_mask,
        label_id_raw[local_keep],
        label_name_raw[local_keep],
        selection_rows,
        sanitize_tag(subset_regex),
    )


def relabel_to_consecutive(label_ids: np.ndarray, label_names: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    unique_old = sorted(np.unique(label_ids).tolist())
    old_to_new = {old: new for new, old in enumerate(unique_old)}
    new_ids = np.asarray([old_to_new[int(x)] for x in label_ids], dtype=np.int32)
    new_names = np.empty(len(unique_old), dtype=object)
    for old, new in old_to_new.items():
        idx = np.where(label_ids == old)[0][0]
        new_names[new] = label_names[idx]
    return new_ids, new_names, old_to_new


# -----------------------------
# Plotting / saving
# -----------------------------

def make_palette(n_class: int):
    base = []
    for cmap_name in ['tab20', 'tab20b', 'tab20c']:
        cmap = plt.colormaps[cmap_name]
        base.extend([cmap(i) for i in range(cmap.N)])
    if n_class <= len(base):
        return base[:n_class]
    extra = plt.colormaps['hsv']
    needed = n_class - len(base)
    base.extend([extra(i / max(1, needed)) for i in range(needed)])
    return base[:n_class]


def plot_embedding(coords, label_id, label_name, title, save_path, args):
    unique_ids = sorted(np.unique(label_id).tolist())
    colors = make_palette(len(unique_ids))
    id_to_color = {uid: colors[i] for i, uid in enumerate(unique_ids)}

    fig = plt.figure(figsize=(12, 9), dpi=200)
    ax = fig.add_subplot(111)

    legend_handles = []
    legend_labels = []
    for uid in unique_ids:
        mask = (label_id == uid)
        idx0 = np.where(mask)[0][0]
        cls_name = str(label_name[idx0])
        artist = ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=args.point_size,
            alpha=args.alpha,
            color=id_to_color[uid],
            edgecolors='none',
            rasterized=True,
        )
        legend_handles.append(artist)
        legend_labels.append(cls_name)

    ax.set_title(title)
    ax.set_xlabel('Dim-1')
    ax.set_ylabel('Dim-2')
    ax.grid(False)

    if args.show_legend:
        seen = set()
        uniq_handles = []
        uniq_labels = []
        for h, lab in zip(legend_handles, legend_labels):
            if lab not in seen:
                seen.add(lab)
                uniq_handles.append(h)
                uniq_labels.append(lab)
        ax.legend(
            uniq_handles,
            uniq_labels,
            loc='center left',
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            ncol=args.legend_cols,
            fontsize=8,
            markerscale=2.0,
        )

    plt.tight_layout()
    stem, _ = os.path.splitext(save_path)
    for _fmt in args.save_formats:
        _save_path = f'{stem}.{_fmt}'
        if _fmt == 'svg':
            plt.savefig(_save_path, bbox_inches='tight')
        else:
            plt.savefig(_save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_coords_csv(save_path, coords, streamline_idx, vis_label_id, vis_label_name):
    with open(save_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['streamline_idx', 'x', 'y', 'label_id', 'label_name'])
        for i in range(coords.shape[0]):
            writer.writerow([
                int(streamline_idx[i]),
                float(coords[i, 0]),
                float(coords[i, 1]),
                int(vis_label_id[i]),
                str(vis_label_name[i]),
            ])


def save_selection_csv(save_path, rows):
    if not rows:
        return
    with open(save_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'tract_id',
            'tract_abbrev',
            'tract_full_name',
            'representative_fine_id',
            'representative_fine_name',
            'num_streamlines',
        ])
        writer.writerows(rows)


def write_json(path: str, obj: dict):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def write_csv_rows(path: str, header: Sequence[str], rows: Sequence[Sequence[object]]):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(list(header))
        writer.writerows(rows)


# -----------------------------
# Quantitative analysis helpers
# -----------------------------

def stratified_subsample_indices(y: np.ndarray, max_n: int, seed: int, min_per_label: int = 2) -> np.ndarray:
    n = len(y)
    if max_n <= 0 or n <= max_n:
        return np.arange(n, dtype=np.int32)

    rng = np.random.default_rng(seed)
    unique, counts = np.unique(y, return_counts=True)
    base = {int(lbl): min(int(cnt), min_per_label) for lbl, cnt in zip(unique.tolist(), counts.tolist())}
    guaranteed = sum(base.values())

    if guaranteed > max_n:
        chosen = []
        for lbl in unique.tolist():
            idx = np.where(y == lbl)[0]
            take = 1 if len(idx) >= 1 else 0
            if take > 0:
                chosen.append(rng.choice(idx, size=take, replace=False))
        flat = np.concatenate(chosen) if chosen else np.arange(min(max_n, n), dtype=np.int32)
        if len(flat) > max_n:
            flat = rng.choice(flat, size=max_n, replace=False)
        return np.sort(flat.astype(np.int32))

    remaining = max_n - guaranteed
    extra_counts = {int(lbl): int(cnt) - base[int(lbl)] for lbl, cnt in zip(unique.tolist(), counts.tolist())}
    weights = np.asarray([max(0, extra_counts[int(lbl)]) for lbl in unique.tolist()], dtype=np.float64)
    extra_alloc = {int(lbl): 0 for lbl in unique.tolist()}

    if remaining > 0 and weights.sum() > 0:
        probs = weights / weights.sum()
        sampled_labels = rng.choice(unique, size=remaining, replace=True, p=probs)
        for lbl in sampled_labels.tolist():
            extra_alloc[int(lbl)] += 1
        for lbl in unique.tolist():
            extra_alloc[int(lbl)] = min(extra_alloc[int(lbl)], extra_counts[int(lbl)])

    selected = []
    for lbl in unique.tolist():
        idx = np.where(y == lbl)[0]
        take = base[int(lbl)] + extra_alloc[int(lbl)]
        if take > 0:
            selected.append(rng.choice(idx, size=take, replace=False))
    out = np.concatenate(selected)
    if len(out) > max_n:
        out = rng.choice(out, size=max_n, replace=False)
    return np.sort(out.astype(np.int32))


def compute_knn_purity(
    x: np.ndarray,
    y: np.ndarray,
    ks: Sequence[int],
    query_indices: Optional[np.ndarray] = None,
) -> Dict[int, float]:
    if query_indices is None:
        query_indices = np.arange(x.shape[0], dtype=np.int32)
    ks = sorted(set(int(k) for k in ks if int(k) > 0))
    if not ks:
        return {}

    max_k = min(max(ks), x.shape[0] - 1)
    if max_k <= 0:
        return {k: float('nan') for k in ks}

    nbrs = NearestNeighbors(n_neighbors=max_k + 1, algorithm='auto')
    nbrs.fit(x)
    _, indices = nbrs.kneighbors(x[query_indices], return_distance=True)

    purity = {}
    qy = y[query_indices]
    for k in ks:
        kk = min(k, max_k)
        neigh = indices[:, 1:kk + 1]
        same = (y[neigh] == qy[:, None])
        purity[k] = float(np.mean(same))
    return purity


def permutation_test_silhouette(
    x: np.ndarray,
    y: np.ndarray,
    n_perm: int,
    seed: int,
) -> Tuple[float, float, np.ndarray]:
    obs = float(silhouette_score(x, y))
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        yp = rng.permutation(y)
        null[i] = float(silhouette_score(x, yp))
    p = (1.0 + float(np.sum(null >= obs))) / (n_perm + 1.0)
    return obs, p, null


def permutation_test_knn_purity(
    x: np.ndarray,
    y: np.ndarray,
    ks: Sequence[int],
    n_perm: int,
    seed: int,
    query_indices: Optional[np.ndarray] = None,
) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, np.ndarray]]:
    obs = compute_knn_purity(x, y, ks, query_indices=query_indices)
    rng = np.random.default_rng(seed)
    null = {int(k): np.empty(n_perm, dtype=np.float64) for k in ks}
    for i in range(n_perm):
        yp = rng.permutation(y)
        cur = compute_knn_purity(x, yp, ks, query_indices=query_indices)
        for k in ks:
            null[int(k)][i] = cur[int(k)]
    pvals = {}
    for k in ks:
        pvals[int(k)] = (1.0 + float(np.sum(null[int(k)] >= obs[int(k)]))) / (n_perm + 1.0)
    return obs, pvals, null


def compute_per_label_metrics(x: np.ndarray, y: np.ndarray, label_names_lookup: Sequence[str]) -> Tuple[List[List[object]], np.ndarray, np.ndarray]:
    unique = np.unique(y)
    centroids = np.zeros((len(unique), x.shape[1]), dtype=np.float64)
    radii_mean = np.zeros(len(unique), dtype=np.float64)
    radii_median = np.zeros(len(unique), dtype=np.float64)
    radii_p90 = np.zeros(len(unique), dtype=np.float64)
    counts = np.zeros(len(unique), dtype=np.int32)

    for i, lab in enumerate(unique.tolist()):
        xi = x[y == lab]
        c = xi.mean(axis=0)
        d = np.linalg.norm(xi - c[None, :], axis=1)
        centroids[i] = c
        radii_mean[i] = float(np.mean(d))
        radii_median[i] = float(np.median(d))
        radii_p90[i] = float(np.percentile(d, 90))
        counts[i] = xi.shape[0]

    centroid_dists = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    np.fill_diagonal(centroid_dists, np.inf)

    rows: List[List[object]] = []
    for i, lab in enumerate(unique.tolist()):
        nn_idx = int(np.argmin(centroid_dists[i]))
        nn_dist = float(centroid_dists[i, nn_idx])
        sep_ratio = nn_dist / max(radii_mean[i], 1e-12)
        rows.append([
            int(lab),
            str(label_names_lookup[int(lab)]),
            int(counts[i]),
            float(radii_mean[i]),
            float(radii_median[i]),
            float(radii_p90[i]),
            int(unique[nn_idx]),
            str(label_names_lookup[int(unique[nn_idx])]),
            nn_dist,
            float(sep_ratio),
        ])
    return rows, unique, centroids


def normalize_for_family(name: str) -> str:
    s = str(name).strip().lower()
    s = re.sub(r'\s*\([^)]*\)', '', s)
    s = re.sub(r'\s+', ' ', s)
    return s


def infer_repeated_families(label_names_lookup: Sequence[str]) -> Dict[str, List[int]]:
    family_to_ids: Dict[str, List[int]] = {}
    for i, name in enumerate(label_names_lookup):
        s = normalize_for_family(str(name))
        m = re.match(r'^(.*?)(?:\s+(\d+|[ivx]+))$', s)
        if m is None:
            continue
        base = m.group(1).strip()
        suffix = m.group(2).strip()
        if len(base) == 0:
            continue
        if suffix.isdigit() or re.fullmatch(r'[ivx]+', suffix) is not None:
            family_to_ids.setdefault(base, []).append(i)
    family_to_ids = {k: sorted(v) for k, v in family_to_ids.items() if len(v) >= 2}
    return family_to_ids


def mean_pairwise_centroid_distance(centroids: np.ndarray, ids: Sequence[int]) -> float:
    ids = list(ids)
    if len(ids) < 2:
        return float('nan')
    pts = centroids[np.asarray(ids, dtype=np.int32)]
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    iu = np.triu_indices(len(ids), k=1)
    return float(np.mean(d[iu]))


def bh_fdr(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n, dtype=np.float64) + 1.0)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out.tolist()


def family_compactness_tests(
    centroids: np.ndarray,
    label_names_lookup: Sequence[str],
    n_perm: int,
    seed: int,
) -> Tuple[List[List[object]], Dict[str, np.ndarray]]:
    families = infer_repeated_families(label_names_lookup)
    rng = np.random.default_rng(seed)
    n_labels = centroids.shape[0]
    all_ids = np.arange(n_labels, dtype=np.int32)

    rows: List[List[object]] = []
    nulls: Dict[str, np.ndarray] = {}
    if len(families) == 0:
        return rows, nulls

    raw_pvals = []
    tmp_rows = []
    for fam_name, fam_ids in sorted(families.items()):
        obs = mean_pairwise_centroid_distance(centroids, fam_ids)
        null = np.empty(n_perm, dtype=np.float64)
        k = len(fam_ids)
        for i in range(n_perm):
            sample = rng.choice(all_ids, size=k, replace=False)
            null[i] = mean_pairwise_centroid_distance(centroids, sample)
        p_lower = (1.0 + float(np.sum(null <= obs))) / (n_perm + 1.0)
        raw_pvals.append(p_lower)
        nulls[fam_name] = null
        tmp_rows.append((fam_name, fam_ids, obs, float(np.mean(null)), float(np.std(null, ddof=0)), p_lower))

    qvals = bh_fdr(raw_pvals)
    for (fam_name, fam_ids, obs, null_mean, null_std, p_lower), q in zip(tmp_rows, qvals):
        member_names = [str(label_names_lookup[i]) for i in fam_ids]
        rows.append([
            fam_name,
            len(fam_ids),
            '|'.join(str(i) for i in fam_ids),
            '|'.join(member_names),
            float(obs),
            float(null_mean),
            float(null_std),
            float(p_lower),
            float(q),
            bool(p_lower < 0.05),
            bool(q < 0.05),
        ])
    return rows, nulls


def summarize_null(arr: np.ndarray) -> Tuple[float, float, float, float, float]:
    return (
        float(np.mean(arr)),
        float(np.std(arr, ddof=0)),
        float(np.percentile(arr, 5)),
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
    )


def format_float(x) -> str:
    if x is None:
        return 'NA'
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    if isinstance(x, (float, np.floating)):
        return f'{float(x):.6f}'
    return str(x)


def analyze_space(
    x: np.ndarray,
    y: np.ndarray,
    label_names_lookup: Sequence[str],
    args,
    rng_seed: int,
    tag: str,
) -> Tuple[dict, List[List[object]], List[List[object]], Dict[str, np.ndarray]]:
    metrics: Dict[str, object] = {}
    metrics['space_tag'] = tag
    metrics['n_samples'] = int(x.shape[0])
    metrics['n_dim'] = int(x.shape[1])
    metrics['n_labels'] = int(len(np.unique(y)))

    idx_score = stratified_subsample_indices(y, args.sample_size_for_scores, rng_seed, min_per_label=2)
    xs = x[idx_score]
    ys = y[idx_score]
    metrics['score_subset_n'] = int(len(idx_score))

    if len(np.unique(ys)) < 2:
        raise RuntimeError(f'Need at least 2 labels for quantitative analysis in {tag}.')

    sil_obs, sil_p, sil_null = permutation_test_silhouette(xs, ys, args.silhouette_permutations, rng_seed + 11)
    metrics['silhouette'] = float(sil_obs)
    metrics['silhouette_perm_p'] = float(sil_p)
    mu, sd, p5, p50, p95 = summarize_null(sil_null)
    metrics['silhouette_null_mean'] = mu
    metrics['silhouette_null_std'] = sd
    metrics['silhouette_null_p5'] = p5
    metrics['silhouette_null_p50'] = p50
    metrics['silhouette_null_p95'] = p95

    metrics['calinski_harabasz'] = float(calinski_harabasz_score(xs, ys))
    metrics['davies_bouldin'] = float(davies_bouldin_score(xs, ys))

    idx_knn_query = idx_score
    knn_obs, knn_p, knn_null = permutation_test_knn_purity(
        x, y, args.knn_values, args.knn_permutations, rng_seed + 23, query_indices=idx_knn_query
    )
    for k in args.knn_values:
        kmu, ksd, kp5, kp50, kp95 = summarize_null(knn_null[int(k)])
        metrics[f'knn_purity_k{k}'] = float(knn_obs[int(k)])
        metrics[f'knn_purity_k{k}_perm_p'] = float(knn_p[int(k)])
        metrics[f'knn_purity_k{k}_null_mean'] = kmu
        metrics[f'knn_purity_k{k}_null_std'] = ksd
        metrics[f'knn_purity_k{k}_null_p5'] = kp5
        metrics[f'knn_purity_k{k}_null_p50'] = kp50
        metrics[f'knn_purity_k{k}_null_p95'] = kp95

    per_label_rows, unique_labels, centroids = compute_per_label_metrics(x, y, label_names_lookup)
    sep_ratios = [float(row[-1]) for row in per_label_rows]
    metrics['per_label_sep_ratio_mean'] = float(np.mean(sep_ratios))
    metrics['per_label_sep_ratio_median'] = float(np.median(sep_ratios))
    metrics['per_label_sep_ratio_min'] = float(np.min(sep_ratios))
    metrics['per_label_sep_ratio_max'] = float(np.max(sep_ratios))

    family_rows, family_nulls = family_compactness_tests(
        centroids=centroids,
        label_names_lookup=[label_names_lookup[int(u)] for u in unique_labels.tolist()],
        n_perm=args.family_permutations,
        seed=rng_seed + 37,
    )
    metrics['n_detected_repeated_families'] = int(len(family_rows))
    metrics['n_family_q_lt_0.05'] = int(sum(1 for row in family_rows if bool(row[10]))) if family_rows else 0
    metrics['n_family_p_lt_0.05'] = int(sum(1 for row in family_rows if bool(row[9]))) if family_rows else 0

    null_dict = {'silhouette': sil_null}
    for k, v in knn_null.items():
        null_dict[f'knn_k{k}'] = v
    null_dict.update(family_nulls)
    return metrics, per_label_rows, family_rows, null_dict


def build_summary_text(
    analysis_metrics: Dict[str, dict],
    args,
    subject_file: str,
    label_level: str,
    subject_id: int,
    split: str,
    aug_idx: int,
    n_selected: int,
    unique_names: Sequence[str],
    subset_regex: Optional[str],
) -> str:
    lines = []
    lines.append('Subject embedding analysis summary')
    lines.append('================================')
    lines.append(f'Input file: {subject_file}')
    lines.append(f'Subject: {subject_id}')
    lines.append(f'Split: {split}')
    lines.append(f'Augmentation index: {aug_idx}')
    lines.append(f'Label level: {label_level}')
    lines.append(f'Subset regex: {subset_regex if subset_regex else "None"}')
    lines.append(f'Number of selected streamlines: {n_selected}')
    lines.append(f'Number of selected labels: {len(unique_names)}')
    lines.append(f'Labels: {", ".join(str(x) for x in unique_names)}')
    lines.append('')

    for tag, metrics in analysis_metrics.items():
        lines.append(f'[{tag}]')
        key_order = [
            'n_samples', 'n_dim', 'n_labels', 'score_subset_n',
            'silhouette', 'silhouette_perm_p', 'silhouette_null_mean', 'silhouette_null_std',
            'calinski_harabasz', 'davies_bouldin',
            'per_label_sep_ratio_mean', 'per_label_sep_ratio_median', 'per_label_sep_ratio_min', 'per_label_sep_ratio_max',
            'n_detected_repeated_families', 'n_family_p_lt_0.05', 'n_family_q_lt_0.05',
        ]
        for key in key_order:
            if key in metrics:
                lines.append(f'  {key}: {format_float(metrics[key])}')
        for k in args.knn_values:
            key1 = f'knn_purity_k{k}'
            key2 = f'knn_purity_k{k}_perm_p'
            if key1 in metrics:
                lines.append(f'  {key1}: {format_float(metrics[key1])}')
            if key2 in metrics:
                lines.append(f'  {key2}: {format_float(metrics[key2])}')
        trust_keys = [k for k in metrics.keys() if k.startswith('trustworthiness_')]
        for key in sorted(trust_keys):
            lines.append(f'  {key}: {format_float(metrics[key])}')
        lines.append('')
    return '\n'.join(lines) + '\n'


# -----------------------------
# Main
# -----------------------------

def main():
    args = parse_args()
    subject_file = find_subject_file(args)
    data = safe_load_npz(subject_file)
    meta, meta_path = load_label_metadata(subject_file, args.label_json)

    x = data['embedding'].astype(np.float32)
    if x.ndim != 2:
        raise ValueError(f'Expected `embedding` with shape [N, D], got {tuple(x.shape)}.')

    if args.normalize_l2:
        x = maybe_l2_normalize(x)

    x_vis_base, pca_desc = maybe_apply_pca(x, args.pca_dim, args.seed)

    mask, label_id_raw, label_name_raw, selection_rows, missing, _ = build_visualization_subset(
        data, meta, args.label_level, args.representative_policy, args.exclude_other
    )

    # import pdb; pdb.set_trace()
    mask, label_id_raw, label_name_raw, selection_rows, subset_tag_auto = apply_subset_regex(
        global_mask=mask,
        label_id_raw=label_id_raw,
        label_name_raw=label_name_raw,
        selection_rows=selection_rows,
        label_level=args.label_level,
        subset_regex=args.subset_regex,
    )

    streamline_idx = np.where(mask)[0]
    x_sel = x[mask]
    x_vis_input = x_vis_base[mask]

    if x_sel.shape[0] == 0:
        raise RuntimeError('No streamlines selected for visualization/analysis.')

    label_id, label_name_lookup, _ = relabel_to_consecutive(label_id_raw, label_name_raw)
    label_name = np.asarray([label_name_lookup[int(i)] for i in label_id], dtype=object)

    subject_id = int(data['subject_id'])
    split = str(data['split'])
    aug_idx = int(data['aug_idx'])
    weight_prefix = str(data['weight_prefix'])

    if args.save_dir:
        save_dir = args.save_dir
    elif os.path.isdir(args.input):
        save_dir = os.path.join(args.input, 'vis')
    else:
        save_dir = os.path.join(os.path.dirname(subject_file), 'vis')
    os.makedirs(save_dir, exist_ok=True)

    base_name = f'{weight_prefix}_{split}_subject{subject_id:05d}_aug{aug_idx:02d}_{args.label_level}'
    if args.subset_tag:
        base_name += f'_{sanitize_tag(args.subset_tag)}'
    elif subset_tag_auto is not None:
        base_name += f'_{subset_tag_auto}'

    title_prefix = (args.title_prefix + ' | ') if args.title_prefix else ''

    print(f'Loaded file: {subject_file}')
    if meta_path:
        print(f'Loaded label metadata: {meta_path}')
    print(f'Embedding shape: {tuple(x.shape)}')
    if pca_desc != 'none':
        print(f'Applied PCA before t-SNE only: {pca_desc}')
    print(f'Label level: {args.label_level} ({len(np.unique(label_id))} unique classes, {x_sel.shape[0]} selected streamlines)')
    if args.exclude_other:
        print('Excluded label: Other (if present)')
    if args.subset_regex:
        print(f'Applied subset regex: {args.subset_regex}')

    if args.label_level == 'representative_fine43':
        chosen_count = sum(1 for row in selection_rows if row[3] != '')
        print(f'Representative policy: {args.representative_policy}')
        print(f'Chosen representative fine classes for {chosen_count} tracts in this run.')
        if missing and not args.subset_regex:
            print('Missing tracts in this subject:')
            for tract_id, abbr, full_name in missing:
                print(f'  [{tract_id:02d}] {abbr} -> {full_name}')
        selection_csv = os.path.join(save_dir, base_name + '_selected_classes.csv')
        save_selection_csv(selection_csv, selection_rows)
        print(f'Saved representative class table to {selection_csv}')

    coords_dict: Dict[str, np.ndarray] = {}

    if args.method == 'tsne':
        coords_tsne = run_tsne(x_vis_input, args)
        coords_dict['tsne'] = coords_tsne
        title = f'{title_prefix}t-SNE | {weight_prefix}/{split} | subject={subject_id} | aug={aug_idx} | {args.label_level}'
        if args.subset_regex:
            title += f' | subset={args.subset_regex}'
        fig_path = os.path.join(save_dir, base_name + '_tsne.png')
        csv_path = os.path.join(save_dir, base_name + '_tsne.csv')
        plot_embedding(coords_tsne, label_id, label_name, title, fig_path, args)
        save_coords_csv(csv_path, coords_tsne, streamline_idx, label_id, label_name)
        print(f"Saved t-SNE figure(s) to {[os.path.splitext(fig_path)[0] + '.' + f for f in args.save_formats]}")
        print(f'Saved t-SNE coordinates to {csv_path}')

    if not args.run_quant_analysis:
        return

    analysis_dir = os.path.join(save_dir, base_name + '_analysis')
    os.makedirs(analysis_dir, exist_ok=True)

    analysis_metrics: Dict[str, dict] = {}

    metrics_128d, per_label_rows, family_rows, nulls = analyze_space(
        x=x_sel,
        y=label_id,
        label_names_lookup=label_name_lookup,
        args=args,
        rng_seed=args.seed,
        tag='embedding_128d',
    )
    analysis_metrics['embedding_128d'] = metrics_128d

    per_label_csv = os.path.join(analysis_dir, 'per_label_metrics_embedding_128d.csv')
    write_csv_rows(
        per_label_csv,
        header=[
            'label_id', 'label_name', 'count', 'mean_radius', 'median_radius', 'p90_radius',
            'nearest_label_id', 'nearest_label_name', 'nearest_centroid_distance', 'separation_ratio'
        ],
        rows=per_label_rows,
    )

    family_csv = os.path.join(analysis_dir, 'family_compactness_embedding_128d.csv')
    write_csv_rows(
        family_csv,
        header=[
            'family_name', 'family_size', 'member_label_ids', 'member_label_names',
            'observed_mean_pairwise_centroid_distance', 'null_mean', 'null_std',
            'perm_p_lower', 'bh_fdr_q', 'p_lt_0.05', 'q_lt_0.05'
        ],
        rows=family_rows,
    )

    np.save(os.path.join(analysis_dir, 'null_silhouette_embedding_128d.npy'), nulls['silhouette'])
    for k in args.knn_values:
        np.save(os.path.join(analysis_dir, f'null_knn_k{k}_embedding_128d.npy'), nulls[f'knn_k{k}'])
    for fam_name, arr in nulls.items():
        if fam_name == 'silhouette' or fam_name.startswith('knn_k'):
            continue
        safe_name = re.sub(r'[^a-zA-Z0-9._-]+', '_', fam_name)
        np.save(os.path.join(analysis_dir, f'null_family_{safe_name}_embedding_128d.npy'), arr)

    for proj_name, coords in coords_dict.items():
        metrics_2d, per_label_rows_2d, family_rows_2d, nulls_2d = analyze_space(
            x=coords.astype(np.float32),
            y=label_id,
            label_names_lookup=label_name_lookup,
            args=args,
            rng_seed=args.seed + 202,
            tag=f'{proj_name}_2d',
        )
        idx_score = stratified_subsample_indices(label_id, args.sample_size_for_scores, args.seed + 303, min_per_label=2)
        tw_k = min(args.trustworthiness_k, max(2, len(idx_score) - 1))
        metrics_2d[f'trustworthiness_k{tw_k}'] = float(
            trustworthiness(x_sel[idx_score], coords[idx_score], n_neighbors=tw_k)
        )
        analysis_metrics[f'{proj_name}_2d'] = metrics_2d

        write_csv_rows(
            os.path.join(analysis_dir, f'per_label_metrics_{proj_name}_2d.csv'),
            header=[
                'label_id', 'label_name', 'count', 'mean_radius', 'median_radius', 'p90_radius',
                'nearest_label_id', 'nearest_label_name', 'nearest_centroid_distance', 'separation_ratio'
            ],
            rows=per_label_rows_2d,
        )
        write_csv_rows(
            os.path.join(analysis_dir, f'family_compactness_{proj_name}_2d.csv'),
            header=[
                'family_name', 'family_size', 'member_label_ids', 'member_label_names',
                'observed_mean_pairwise_centroid_distance', 'null_mean', 'null_std',
                'perm_p_lower', 'bh_fdr_q', 'p_lt_0.05', 'q_lt_0.05'
            ],
            rows=family_rows_2d,
        )
        np.save(os.path.join(analysis_dir, f'null_silhouette_{proj_name}_2d.npy'), nulls_2d['silhouette'])
        for k in args.knn_values:
            np.save(os.path.join(analysis_dir, f'null_knn_k{k}_{proj_name}_2d.npy'), nulls_2d[f'knn_k{k}'])

    metrics_json = os.path.join(analysis_dir, 'analysis_metrics.json')
    write_json(metrics_json, analysis_metrics)

    summary_txt = os.path.join(analysis_dir, 'analysis_summary.txt')
    summary = build_summary_text(
        analysis_metrics=analysis_metrics,
        args=args,
        subject_file=subject_file,
        label_level=args.label_level,
        subject_id=subject_id,
        split=split,
        aug_idx=aug_idx,
        n_selected=int(x_sel.shape[0]),
        unique_names=[str(x) for x in label_name_lookup.tolist()],
        subset_regex=args.subset_regex,
    )
    with open(summary_txt, 'w', encoding='utf-8') as f:
        f.write(summary)

    print(f'Saved quantitative analysis to: {analysis_dir}')
    print(f'Summary file: {summary_txt}')
    print(f'Metrics JSON: {metrics_json}')
    print(f'Per-label metrics CSV: {per_label_csv}')
    print(f'Family compactness CSV: {family_csv}')


if __name__ == '__main__':
    main()
