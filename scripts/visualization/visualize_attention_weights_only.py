#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def set_nature_style():
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch visualize attention weights only (Nature-style) and save PDFs."
    )
    parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="根目录。脚本会递归查找 summary.json。",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="attention_weight_pdfs",
        help="输出目录。",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=None,
        help="强制使用的 top-k。默认优先用 summary.json / payload 里的值。",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="最多处理多少个 example。默认处理全部。",
    )
    parser.add_argument(
        "--versions",
        nargs="+",
        default=["top10_only", "top10_vs_global", "overview"],
        choices=["top10_only", "top10_vs_global", "overview"],
        help="要输出的图版本。",
    )
    return parser.parse_args()


def find_example_dirs(root: Path) -> List[Path]:
    summary_files = sorted(root.rglob("summary.json"))
    example_dirs = []
    for summary_file in summary_files:
        folder = summary_file.parent
        if (folder / "attention_payload.npy").exists():
            example_dirs.append(folder)
            continue

        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                summary = json.load(f)
            payload_path = summary.get("payload_path", "")
            if payload_path:
                payload_file = Path(payload_path)
                if payload_file.exists():
                    example_dirs.append(folder)
        except Exception:
            pass
    return example_dirs


def load_example(example_dir: Path) -> Dict:
    summary_path = example_dir / "summary.json"
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    payload_path = example_dir / "attention_payload.npy"
    if not payload_path.exists():
        candidate = summary.get("payload_path", "")
        if candidate:
            candidate_path = Path(candidate)
            if candidate_path.exists():
                payload_path = candidate_path
            else:
                raise FileNotFoundError(f"找不到 payload: {payload_path} 也找不到 {candidate_path}")
        else:
            raise FileNotFoundError(f"找不到 payload: {payload_path}")

    payload = np.load(payload_path, allow_pickle=True).item()
    return {"summary": summary, "payload": payload, "example_dir": example_dir}


def _as_str_array(x) -> np.ndarray:
    arr = np.asarray(x, dtype=object)
    return np.array([str(v) for v in arr.tolist()], dtype=object)


def extract_attention_arrays(payload: Dict, summary: Dict, forced_topk: int = None) -> Dict:
    query_idx = int(payload.get("query_streamline_idx", summary.get("query_idx", -1)))

    if "attention_weights_nonself" in payload and "attention_target_indices_nonself" in payload:
        weights_nonself = np.asarray(payload["attention_weights_nonself"], dtype=np.float64)
        target_idx_nonself = np.asarray(payload["attention_target_indices_nonself"], dtype=np.int64)
    elif "attention_weights_full_row" in payload:
        full_row = np.asarray(payload["attention_weights_full_row"], dtype=np.float64)
        all_idx = np.arange(full_row.shape[0], dtype=np.int64)
        mask = all_idx != query_idx
        weights_nonself = full_row[mask]
        target_idx_nonself = all_idx[mask]
    else:
        raise KeyError("payload 中缺少 attention_weights_nonself / attention_weights_full_row")

    order_desc = np.argsort(-weights_nonself)
    weights_sorted = weights_nonself[order_desc]
    target_sorted = target_idx_nonself[order_desc]

    k = forced_topk
    if k is None:
        if "topk_attention_weights" in payload:
            k = len(payload["topk_attention_weights"])
        else:
            k = int(summary.get("topk", 10))
    k = max(1, min(int(k), len(weights_sorted)))

    top_weights = weights_sorted[:k]
    top_targets = target_sorted[:k]

    tract_labels = payload.get("tract_labels", {})
    coarse_abbrev_all = None
    coarse_full_all = None
    if isinstance(tract_labels, dict):
        if "coarse_label_abbrev" in tract_labels:
            coarse_abbrev_all = _as_str_array(tract_labels["coarse_label_abbrev"])
        if "coarse_label_full" in tract_labels:
            coarse_full_all = _as_str_array(tract_labels["coarse_label_full"])

    if coarse_abbrev_all is None:
        coarse_abbrev_nonself = np.array(["NA"] * len(weights_nonself), dtype=object)
        coarse_abbrev_top = np.array(["NA"] * len(top_weights), dtype=object)
    else:
        coarse_abbrev_nonself = coarse_abbrev_all[target_idx_nonself]
        coarse_abbrev_top = coarse_abbrev_all[top_targets]

    if coarse_full_all is None:
        coarse_full_nonself = np.array(["NA"] * len(weights_nonself), dtype=object)
        coarse_full_top = np.array(["NA"] * len(top_weights), dtype=object)
    else:
        coarse_full_nonself = coarse_full_all[target_idx_nonself]
        coarse_full_top = coarse_full_all[top_targets]

    return {
        "query_idx": query_idx,
        "weights_nonself": weights_nonself,
        "target_idx_nonself": target_idx_nonself,
        "weights_sorted": weights_sorted,
        "target_sorted": target_sorted,
        "top_weights": top_weights,
        "top_targets": top_targets,
        "k": k,
        "coarse_abbrev_nonself": coarse_abbrev_nonself,
        "coarse_abbrev_top": coarse_abbrev_top,
        "coarse_full_nonself": coarse_full_nonself,
        "coarse_full_top": coarse_full_top,
    }


def aggregate_by_label(labels: np.ndarray, weights: np.ndarray) -> List[Tuple[str, float, int]]:
    stats = {}
    for lab, w in zip(labels.tolist(), weights.tolist()):
        lab = str(lab)
        if lab not in stats:
            stats[lab] = {"sum": 0.0, "count": 0}
        stats[lab]["sum"] += float(w)
        stats[lab]["count"] += 1

    rows = [(lab, vals["sum"], vals["count"]) for lab, vals in stats.items()]
    rows.sort(key=lambda x: (-x[1], -x[2], x[0]))
    return rows


def format_title(summary: Dict, arrs: Dict) -> str:
    subject_id = summary.get("subject_id", "NA")
    ex_idx = summary.get("example_idx", "NA")
    query_idx = summary.get("query_idx", arrs["query_idx"])
    query_tract = summary.get("query_coarse_abbrev", "NA")
    attn_tag = summary.get("attn_tag", "NA")
    return f"Example {ex_idx} | subject {subject_id} | query {query_idx} | tract {query_tract} | {attn_tag}"


def prettify_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")
    return ax


def plot_topk_bar(ax, arrs: Dict):
    k = arrs["k"]
    weights = arrs["top_weights"][::-1]
    tracts = arrs["coarse_abbrev_top"][::-1]
    idxs = arrs["top_targets"][::-1]

    y = np.arange(k)
    labels = [f"{k-i:02d}  {tracts[i]}  #{idxs[i]}" for i in range(k)]
    ax.barh(y, weights, color="black", alpha=0.85, height=0.72)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Attention weight")
    ax.set_title(f"Top-{k} attention weights")
    prettify_axes(ax)


def plot_sorted_global(ax, arrs: Dict):
    n = len(arrs["weights_sorted"])
    x = np.arange(1, n + 1)
    y = arrs["weights_sorted"]

    ax.plot(x, y, color="0.55", lw=1.2)
    ax.scatter(
        np.arange(1, arrs["k"] + 1),
        arrs["top_weights"],
        s=16,
        color="black",
        zorder=3,
        label=f"Top-{arrs['k']}",
    )
    ax.set_xlabel("Rank among all non-self streamlines")
    ax.set_ylabel("Attention weight")
    ax.set_title("Top-k versus global rank")
    ax.set_yscale("log")
    ax.legend(frameon=False, loc="upper right")
    prettify_axes(ax)


def plot_cumulative_mass(ax, arrs: Dict):
    y = arrs["weights_sorted"]
    x = np.arange(1, len(y) + 1)
    cum = np.cumsum(y)
    total = float(cum[-1]) if len(cum) else 1.0
    cum_share = cum / max(total, 1e-12)

    ax.plot(x / len(y), cum_share, color="black", lw=1.3)
    frac_topk = arrs["k"] / len(y)
    topk_share = float(np.sum(arrs["top_weights"])) / max(total, 1e-12)

    ax.axvline(frac_topk, color="0.6", lw=1.0, ls="--")
    ax.axhline(topk_share, color="0.6", lw=1.0, ls="--")
    ax.scatter([frac_topk], [topk_share], color="black", s=18, zorder=3)

    ax.text(
        frac_topk,
        min(topk_share + 0.06, 0.98),
        f"Top-{arrs['k']} captures\n{topk_share*100:.1f}%",
        ha="center",
        va="bottom",
    )
    ax.set_xlabel("Fraction of streamlines (sorted by attention)")
    ax.set_ylabel("Cumulative attention mass")
    ax.set_title("Attention concentration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    prettify_axes(ax)


def plot_label_share(ax, labels: np.ndarray, weights: np.ndarray, title: str, topn: int = 10):
    rows = aggregate_by_label(labels, weights)[:topn]
    names = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]

    ax.barh(np.arange(len(rows)), vals, color="black", alpha=0.85, height=0.72)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Summed attention weight")
    ax.set_title(title)
    prettify_axes(ax)


def make_fig_top10_only(summary: Dict, arrs: Dict):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    plot_topk_bar(ax, arrs)
    fig.suptitle(format_title(summary, arrs), y=1.02, fontsize=8)
    fig.tight_layout()
    return fig


def make_fig_top10_vs_global(summary: Dict, arrs: Dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    plot_sorted_global(axes[0], arrs)
    plot_cumulative_mass(axes[1], arrs)
    fig.suptitle(format_title(summary, arrs), y=1.04, fontsize=8)
    fig.tight_layout()
    return fig


def make_fig_overview(summary: Dict, arrs: Dict):
    fig = plt.figure(figsize=(7.4, 5.5))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    plot_topk_bar(ax1, arrs)
    plot_sorted_global(ax2, arrs)
    plot_cumulative_mass(ax3, arrs)
    plot_label_share(
        ax4,
        labels=arrs["coarse_abbrev_nonself"],
        weights=arrs["weights_nonself"],
        title="All-streamline tract contribution",
        topn=10,
    )

    fig.suptitle(format_title(summary, arrs), y=1.01, fontsize=8)
    fig.tight_layout()
    return fig


FIG_BUILDERS = {
    "top10_only": make_fig_top10_only,
    "top10_vs_global": make_fig_top10_vs_global,
    "overview": make_fig_overview,
}


def save_single_example_pdfs(item: Dict, out_dir: Path, versions: List[str], forced_topk: int = None):
    summary = item["summary"]
    payload = item["payload"]
    arrs = extract_attention_arrays(payload, summary, forced_topk=forced_topk)

    example_name = summary.get("folder_name", item["example_dir"].name)
    example_out = out_dir / example_name
    example_out.mkdir(parents=True, exist_ok=True)

    for version in versions:
        fig = FIG_BUILDERS[version](summary, arrs)
        pdf_path = example_out / f"{version}.pdf"
        fig.savefig(pdf_path)
        plt.close(fig)


def save_merged_pdfs(items: List[Dict], out_dir: Path, versions: List[str], forced_topk: int = None):
    merged_dir = out_dir / "_merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    for version in versions:
        merged_pdf = merged_dir / f"{version}_all_examples.pdf"
        with PdfPages(merged_pdf) as pdf:
            for item in items:
                summary = item["summary"]
                payload = item["payload"]
                arrs = extract_attention_arrays(payload, summary, forced_topk=forced_topk)
                fig = FIG_BUILDERS[version](summary, arrs)
                pdf.savefig(fig)
                plt.close(fig)


def main():
    args = parse_args()
    set_nature_style()

    root = Path(args.root).resolve()
    out_dir = Path(args.outdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    example_dirs = find_example_dirs(root)
    if args.max_examples is not None:
        example_dirs = example_dirs[:args.max_examples]

    if len(example_dirs) == 0:
        raise FileNotFoundError(f"在 {root} 下没有找到可用的 summary.json / attention_payload.npy")

    items = []
    for ex_dir in example_dirs:
        try:
            items.append(load_example(ex_dir))
        except Exception as e:
            print(f"[跳过] {ex_dir} -> {e}")

    if len(items) == 0:
        raise RuntimeError("没有成功读取任何 example。")

    for item in items:
        save_single_example_pdfs(
            item=item,
            out_dir=out_dir,
            versions=args.versions,
            forced_topk=args.topk,
        )

    save_merged_pdfs(
        items=items,
        out_dir=out_dir,
        versions=args.versions,
        forced_topk=args.topk,
    )

    print(f"Done. 共处理 {len(items)} 个 examples.")
    print(f"输出目录: {out_dir}")


if __name__ == "__main__":
    main()
