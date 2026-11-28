#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="按照 test.ipynb 运行三张照片的中性原子态分辨成像分析。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-dir", required=True, help="TIFF 数据目录")
    parser.add_argument("--reference-dataset-dir", required=True, help="参考 TIFF 图像目录")
    parser.add_argument("--output-dir", default="output", help="图片输出目录")
    parser.add_argument(
        "--formats", nargs="+", choices=("png", "jpg"), default=("png", "jpg"),
        help="需要保存的图片格式",
    )
    parser.add_argument("--initial-index", type=int, default=0, help="初始占据照片的索引")
    parser.add_argument("--state-index", type=int, default=1, help="F=2 态成像照片的索引")
    parser.add_argument("--occupancy-index", type=int, default=2, help="最终占据照片的索引")
    parser.add_argument("--f2-threshold", type=float, default=-407.0, help="F=2 计数阈值")
    parser.add_argument("--occupancy-threshold", type=float, default=-412.0, help="全部光阱图的最终占据阈值")
    parser.add_argument("--occupied-occupancy-threshold", type=float, default=-414.0, help="初始已占据光阱图的最终占据阈值")
    parser.add_argument("--cmin", type=float, default=-450.0, help="直方图和散点图坐标下限")
    parser.add_argument("--cmax", type=float, default=-320.0, help="直方图和散点图坐标上限")
    parser.add_argument("--num-bins", type=int, default=100, help="直方图区间数量")
    parser.add_argument("--lattice-size", type=int, nargs=2, default=(1, 10), help="阵列尺寸")
    return parser.parse_args()


def make_analyzer(args):
    try:
        from ryd_tools import preprocessor_nn_single
    except ImportError as error:
        raise RuntimeError(
            "无法导入 ryd_tools。请使用服务器上原来能够运行 test.ipynb 的 Python 环境。"
        ) from error

    conv_core = np.array([
        [-0.47, -0.50, -0.36, -0.43, -0.49, -0.49, -0.41],
        [-0.33, -0.51, 0.20, 0.53, -0.17, -0.42, -0.29],
        [-0.06, -0.51, 0.78, 2.26, 0.88, -0.43, -0.21],
        [0.02, -0.20, 1.03, 2.29, 1.33, -0.30, -0.05],
        [-0.21, -0.20, 0.05, 0.72, 0.42, -0.32, -0.31],
        [-0.37, -0.44, -0.46, -0.35, -0.24, -0.44, -0.51],
        [-0.45, -0.47, -0.50, -0.44, -0.44, -0.44, -0.47],
    ], dtype=np.float32)
    conv_core /= np.sum(np.abs(conv_core))

    params = dict(
        dataset_dir=args.dataset_dir,
        reference_dataset_dir=args.reference_dataset_dir,
        conv_core=conv_core,
        filetype=".tiff",
        lattice_size=list(args.lattice_size),
        find_peaks_args_x=dict(distance=1, width=1, height=1),
        find_peaks_args_y=dict(distance=1, width=1, height=7),
        defined_threshold=-405 * np.ones(list(args.lattice_size)),
        selected_idx=args.initial_index,
        up_search_range=3,
        down_search_range=3,
        left_search_range=3,
        right_search_range=3,
        method="std",
        show_ref_plot=True,
    )
    return preprocessor_nn_single(**params)


def get_counts(analyzer, index, num_bins):
    print(f"正在读取 selected_idx={index} 的计数数据...", flush=True)
    analyzer.selected_idx = index
    if index == 0:
        preview_range = dict(cmin=-500, cmax=-200, xc1=-420, xc2=-320)
    else:
        preview_range = dict(cmin=-450, cmax=-290, xc1=-380, xc2=-420)
    frame = analyzer.fast_preview(
        num_bins=num_bins,
        show_hist=True,
        show_log=True,
        plot=False,
        **preview_range,
    )
    counts = np.asarray(frame)
    if counts.size == 0:
        raise ValueError(f"索引 {index} 的照片没有返回任何计数数据。")
    return counts


def save_figure(fig, stem, output_dir, formats):
    for image_format in formats:
        path = output_dir / f"{stem}.{image_format}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"已保存：{path}", flush=True)
    plt.close(fig)


def save_reference_figure(analyzer, output_dir, formats):
    reference = np.asarray(analyzer.im_ref)
    xlist = np.asarray(analyzer.xlist).reshape(-1)
    ylist = np.asarray(analyzer.ylist).reshape(-1)
    if xlist.size != ylist.size:
        raise ValueError("参考图中原子位置的 xlist 和 ylist 长度不一致。")

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(reference)
    ax.scatter(xlist, ylist, facecolors="none", edgecolors="k", s=35)
    ax.set_title("Reference image and detected traps")
    fig.colorbar(image, ax=ax, label="Counts")
    save_figure(fig, "reference_sites", output_dir, formats)


def make_histograms(f2_counts, occupancy_counts, cmin, cmax, num_bins):
    bins = np.linspace(cmin, cmax, num_bins + 1)
    f2_hist, _ = np.histogram(f2_counts, bins=bins)
    occupancy_hist, _ = np.histogram(occupancy_counts, bins=bins)
    return f2_hist, occupancy_hist, bins


def save_histogram_figure(
    f2_counts, occupancy_counts, cmin, cmax, num_bins,
    stem, title, output_dir, formats,
):
    f2_hist, occupancy_hist, bins = make_histograms(
        f2_counts, occupancy_counts, cmin, cmax, num_bins
    )
    width = (cmax - cmin) / num_bins

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(bins[:-1], f2_hist, width=width, align="edge", alpha=0.5, label=r"$|F=2\rangle$")
    ax.bar(bins[:-1], occupancy_hist, width=width, align="edge", alpha=0.5)
    ax.set_xlabel("Counts")
    ax.set_ylabel("Number of traps")
    ax.set_title(title)
    ax.legend()
    save_figure(fig, stem, output_dir, formats)


def save_scatter_figure(
    f2_counts, occupancy_counts, f2_threshold, occupancy_threshold,
    cmin, cmax, num_bins, stem, title, output_dir, formats,
):
    f2_hist, occupancy_hist, bins = make_histograms(
        f2_counts, occupancy_counts, cmin, cmax, num_bins
    )
    width = (cmax - cmin) / num_bins

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(occupancy_counts, f2_counts, s=14, alpha=0.65)
    ax.set_xlabel("Image 3: occupancy counts")
    ax.set_ylabel("Image 2: F=2 counts")
    ax.set_xlim(cmin, cmax)
    ax.set_ylim(cmin, cmax)
    ax.axhline(f2_threshold, color="k", linestyle="--")
    ax.axvline(occupancy_threshold, color="k", linestyle="--")
    ax.set_title(title)

    divider = make_axes_locatable(ax)
    ax_top = divider.append_axes("top", 1.2, pad=0.1, sharex=ax)
    ax_top.bar(bins[:-1], occupancy_hist, width=width, align="edge")
    ax_top.axvline(occupancy_threshold, color="k", linestyle="--")
    ax_top.set_yscale("log")
    ax_top.xaxis.set_tick_params(labelbottom=False)

    ax_right = divider.append_axes("right", 1.2, pad=0.1, sharey=ax)
    ax_right.barh(bins[:-1], f2_hist, height=width, align="edge")
    ax_right.axhline(f2_threshold, color="k", linestyle="--")
    ax_right.set_xscale("log")
    ax_right.yaxis.set_tick_params(labelleft=False)

    save_figure(fig, stem, output_dir, formats)


def run(args):
    if args.cmax <= args.cmin:
        raise ValueError("cmax 必须大于 cmin。")
    if args.num_bins <= 0:
        raise ValueError("num-bins 必须是正整数。")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("正在初始化 TIFF 图像分析器...", flush=True)
    analyzer = make_analyzer(args)
    plt.close("all")
    print("图像分析器初始化完成，正在保存参考图...", flush=True)
    save_reference_figure(analyzer, output_dir, args.formats)

    print(f"正在计算 selected_idx={args.initial_index} 的初始占据...", flush=True)
    analyzer.selected_idx = args.initial_index
    initial_occupancy, _ = analyzer.get_occupations()
    initial_occupancy = np.asarray(initial_occupancy)
    print("初始占据计算完成。", flush=True)

    f2_counts = get_counts(analyzer, args.state_index, args.num_bins)
    occupancy_counts = get_counts(analyzer, args.occupancy_index, args.num_bins)

    if f2_counts.size != occupancy_counts.size:
        raise ValueError(
            f"F=2 与最终占据数据的元素数量不一致：{f2_counts.shape} 和 {occupancy_counts.shape}。"
        )
    if initial_occupancy.size != f2_counts.size:
        raise ValueError(
            f"初始占据与后续计数数据的元素数量不一致：{initial_occupancy.shape} 和 {f2_counts.shape}。"
        )

    occupied_mask = (initial_occupancy == 1).reshape(-1)
    f2_flat = f2_counts.reshape(-1)
    occupancy_flat = occupancy_counts.reshape(-1)
    f2_occupied = f2_flat[occupied_mask]
    occupancy_occupied = occupancy_flat[occupied_mask]

    print(f"全部光阱样本数：{f2_flat.size}")
    print(f"初始已占据样本数：{occupied_mask.sum()}")
    print(f"绘图计数范围：[{args.cmin}, {args.cmax}]")

    save_histogram_figure(
        f2_flat, occupancy_flat, args.cmin, args.cmax, args.num_bins,
        "all_sites_histogram", "All traps", output_dir, args.formats,
    )
    save_scatter_figure(
        f2_flat, occupancy_flat, args.f2_threshold, args.occupancy_threshold,
        args.cmin, args.cmax, args.num_bins, "all_sites_scatter",
        "All traps", output_dir, args.formats,
    )

    if not np.any(occupied_mask):
        print(
            "警告：第一张照片中没有任何 sodd == 1 的已占据光阱；"
            "已保留全部光阱图，跳过 occupied_only 图。"
        )
        return

    save_histogram_figure(
        f2_occupied, occupancy_occupied, args.cmin, args.cmax, args.num_bins,
        "occupied_only_histogram", "Initially occupied traps only",
        output_dir, args.formats,
    )
    save_scatter_figure(
        f2_occupied, occupancy_occupied, args.f2_threshold,
        args.occupied_occupancy_threshold, args.cmin, args.cmax, args.num_bins,
        "occupied_only_scatter", "Initially occupied traps only",
        output_dir, args.formats,
    )


if __name__ == "__main__":
    run(parse_args())
