#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from state_resolved_imaging import get_counts, make_analyzer


def parse_args():
    parser = argparse.ArgumentParser(
        description="只分析一个文件夹的第一张照片，输出计数范围和直方图以辅助选择 threshold。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-dir", required=True, help="单组 TIFF 数据目录")
    parser.add_argument(
        "--reference-dataset-dir",
        help="参考图目录；省略时使用 dataset-dir",
    )
    parser.add_argument("--initial-index", type=int, default=0, help="第一张照片的索引")
    parser.add_argument("--current-threshold", type=float, default=-405.0, help="当前 defined_threshold")
    parser.add_argument("--num-bins", type=int, default=100, help="直方图区间数量")
    parser.add_argument("--lattice-size", type=int, nargs=2, default=(1, 10), help="阵列尺寸")
    parser.add_argument("--output-dir", default="threshold_inspection", help="结果输出目录")
    return parser.parse_args()


def run(args):
    if args.num_bins <= 0:
        raise ValueError("num-bins 必须是正整数。")

    args.reference_dataset_dir = args.reference_dataset_dir or args.dataset_dir
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"数据目录：{args.dataset_dir}", flush=True)
    print(f"参考图目录：{args.reference_dataset_dir}", flush=True)
    analyzer = make_analyzer(args)
    counts = get_counts(analyzer, args.initial_index, args.num_bins).reshape(-1)
    counts = counts[np.isfinite(counts)]
    if counts.size == 0:
        raise ValueError("第一张照片没有有限的计数值。")

    percentile_levels = (0, 1, 5, 25, 50, 75, 95, 99, 100)
    percentile_values = np.percentile(counts, percentile_levels)
    summary = {
        "dataset_dir": str(Path(args.dataset_dir).expanduser().resolve()),
        "reference_dataset_dir": str(Path(args.reference_dataset_dir).expanduser().resolve()),
        "selected_idx": args.initial_index,
        "current_defined_threshold": args.current_threshold,
        "sample_count": int(counts.size),
        "counts_min": float(counts.min()),
        "counts_max": float(counts.max()),
        "percentiles": {
            f"p{level}": float(value)
            for level, value in zip(percentile_levels, percentile_values)
        },
    }

    summary_path = output_dir / "first_image_threshold_range.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(counts, bins=args.num_bins, color="tab:blue", alpha=0.75)
    if counts.min() <= args.current_threshold <= counts.max():
        ax.axvline(
            args.current_threshold,
            color="k",
            linestyle="--",
            label=f"Current threshold: {args.current_threshold:g}",
        )
        ax.legend()
    ax.set_xlabel("Image 1 counts")
    ax.set_ylabel("Number of samples")
    ax.set_title(f"First image count distribution (selected_idx={args.initial_index})")
    histogram_path = output_dir / "first_image_counts_histogram.png"
    fig.savefig(histogram_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"有效样本数：{counts.size}")
    print(f"计数范围：[{counts.min():.6f}, {counts.max():.6f}]")
    print(
        "百分位数："
        + ", ".join(
            f"p{level}={value:.6f}"
            for level, value in zip(percentile_levels, percentile_values)
        )
    )
    print(f"当前 threshold：{args.current_threshold:g}")
    print(f"直方图：{histogram_path}")
    print(f"JSON 汇总：{summary_path}")
    print("注意：最小值和最大值是计数范围；实际 threshold 应根据空阱暗峰与有原子亮峰之间的谷值选择。")


if __name__ == "__main__":
    run(parse_args())
