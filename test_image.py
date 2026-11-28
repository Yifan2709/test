#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

from state_resolved_imaging import get_counts, make_analyzer


def parse_args():
    parser = argparse.ArgumentParser(
        description="复用主脚本计算逻辑，逐图复刻 test.ipynb 的四张统计图。"
    )
    parser.add_argument("--dataset-dir", required=True, help="单组 TIFF 数据目录")
    parser.add_argument("--reference-dataset-dir", help="参考图目录；省略时使用 dataset-dir")
    parser.add_argument("--output-dir", default="output_test_image", help="独立图片输出目录")
    parser.add_argument(
        "--formats", nargs="+", choices=("png", "jpg"), default=("png",),
        help="图片格式",
    )
    return parser.parse_args()


def save_figure(fig, stem, output_dir, formats):
    for image_format in formats:
        path = output_dir / f"{stem}.{image_format}"
        fig.savefig(path, dpi=100)
        print(f"已保存：{path}", flush=True)
    plt.close(fig)


def save_histogram(fl0, fl1, stem, output_dir, formats):
    cmax = -320
    cmin = -450
    fig = plt.figure(figsize=(6, 2))
    ax = fig.add_subplot(111)
    bar0, bins0 = np.histogram(fl0.reshape(-1), bins=np.linspace(cmin, cmax, 100))
    ax.bar(
        bins0[:-1], bar0, width=(cmax-cmin)/100,
        label=r"$|F=2\rangle$", alpha=0.5,
    )
    bar1, bins1 = np.histogram(fl1.reshape(-1), bins=np.linspace(cmin, cmax, 100))
    ax.bar(bins1[:-1], bar1, width=(cmax-cmin)/100, alpha=0.5)
    ax.legend()
    save_figure(fig, stem, output_dir, formats)


def save_scatter(
    fl0, fl1, thresx, thresy, title,
    vertical_ymax, stem, output_dir, formats,
):
    cmax = -320
    cmin = -450
    bar0, bins0 = np.histogram(fl0.reshape(-1), bins=np.linspace(cmin, cmax, 100))
    bar1, bins1 = np.histogram(fl1.reshape(-1), bins=np.linspace(cmin, cmax, 100))

    fig, ax = plt.subplots(figsize=(6, 6))
    if title is not None:
        fig.suptitle(title, fontsize=14)
    ax.scatter(x=fl1, y=fl0)
    divider = make_axes_locatable(ax)

    ax.set_xlabel("Image3: occupancy counts")
    ax.set_ylabel("Image2: F=2 counts")
    ax.plot([-450, -280], [thresx, thresx], "k--")
    ax.plot([thresy, thresy], [-450, vertical_ymax], "k--")

    ax_barx = divider.append_axes("top", 1.2, pad=0.1, sharex=ax)
    ax_barx.xaxis.set_tick_params(labelbottom=False)
    ax_barx.bar(bins1[:-1], bar1, width=(cmax-cmin)/100)
    ax_barx.plot([thresy, thresy], [0, 100], "k--")
    ax_barx.set_yscale("log")

    ax_bary = divider.append_axes("right", 1.2, pad=0.1, sharey=ax)
    ax_bary.yaxis.set_tick_params(labelleft=False)
    ax_bary.barh(bins0[:-1], bar0, height=(cmax-cmin)/100)
    ax_bary.plot([0, 100], [thresx, thresx], "k--")
    ax_bary.set_xscale("log")

    save_figure(fig, stem, output_dir, formats)


def run(args):
    args.reference_dataset_dir = args.reference_dataset_dir or args.dataset_dir
    args.initial_index = 0
    args.lattice_size = (1, 10)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("正在按照 test.ipynb 初始化分析器...", flush=True)
    analyzer = make_analyzer(args)
    plt.close("all")

    fl0 = get_counts(analyzer, 1, 100)
    fl0 = fl0.reshape(-1, 20)
    fl1 = get_counts(analyzer, 2, 100)
    fl1 = fl1.reshape(-1, 20)

    save_histogram(fl0, fl1, "all_sites_histogram", output_dir, args.formats)
    save_scatter(
        fl0, fl1, thresx=-412, thresy=-407, title=None,
        vertical_ymax=-320, stem="all_sites_scatter",
        output_dir=output_dir, formats=args.formats,
    )

    analyzer.selected_idx = 0
    sodd, _ = analyzer.get_occupations()
    print(f"sodd shape: {sodd.shape}", flush=True)

    fl0 = get_counts(analyzer, 1, 100)
    print(f"filtered fl0 shape: {fl0[np.where(sodd == 1)].shape}", flush=True)
    fl0 = fl0[np.where(sodd == 1)]
    fl1 = get_counts(analyzer, 2, 100)
    fl1 = fl1[np.where(sodd == 1)]

    save_histogram(fl0, fl1, "occupied_only_histogram", output_dir, args.formats)
    save_scatter(
        fl0, fl1, thresx=-414, thresy=-407,
        title="f_repeat_1.6MHz_Bias_2V", vertical_ymax=-300,
        stem="occupied_only_scatter", output_dir=output_dir, formats=args.formats,
    )


if __name__ == "__main__":
    run(parse_args())
