#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np


CACHE_VERSION = 1


def parse_args():
    parser = argparse.ArgumentParser(
        description="将 TIFF 计数缓存与态分辨成像分析分离，保持 test.ipynb 的绘图样式。"
    )
    parser.add_argument("--dataset-dir", required=True, help="单组 TIFF 数据目录")
    parser.add_argument("--reference-dataset-dir", help="参考图目录；省略时使用 dataset-dir")
    parser.add_argument("--output-dir", default="output", help="缓存、评分和图片输出目录")
    parser.add_argument(
        "--formats", nargs="+", choices=("png", "jpg"), default=("png",),
        help="图片格式",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cache-only", action="store_true", help="只处理 TIFF 并写入缓存")
    mode.add_argument("--analysis-only", action="store_true", help="只读取缓存，不导入 ryd_tools")
    parser.add_argument("--refresh-cache", action="store_true", help="忽略已有缓存并重新处理 TIFF")
    return parser.parse_args()


def make_conv_core():
    conv_core = np.array([
        [-0.47, -0.50, -0.36, -0.43, -0.49, -0.49, -0.41],
        [-0.33, -0.51, 0.20, 0.53, -0.17, -0.42, -0.29],
        [-0.06, -0.51, 0.78, 2.26, 0.88, -0.43, -0.21],
        [0.02, -0.20, 1.03, 2.29, 1.33, -0.30, -0.05],
        [-0.21, -0.20, 0.05, 0.72, 0.42, -0.32, -0.31],
        [-0.37, -0.44, -0.46, -0.35, -0.24, -0.44, -0.51],
        [-0.45, -0.47, -0.50, -0.44, -0.44, -0.44, -0.47],
    ], dtype=np.float32)
    return conv_core / np.sum(np.abs(conv_core))


def cache_metadata(args):
    conv_core = make_conv_core()
    return {
        "cache_version": CACHE_VERSION,
        "dataset_dir": str(Path(args.dataset_dir).expanduser().resolve()),
        "reference_dataset_dir": str(Path(args.reference_dataset_dir).expanduser().resolve()),
        "conv_core_sha256": hashlib.sha256(conv_core.tobytes()).hexdigest(),
        "defined_threshold": -405,
        "lattice_size": list(args.lattice_size),
        "selected_indices": [0, 1, 2],
    }


def make_analyzer(args):
    try:
        from ryd_tools import preprocessor_nn_single
    except ImportError as error:
        raise RuntimeError(
            "无法导入 ryd_tools。缓存阶段必须使用能够运行 test.ipynb 的 Python 环境。"
        ) from error

    params = dict(
        dataset_dir=args.dataset_dir,
        reference_dataset_dir=args.reference_dataset_dir,
        conv_core=make_conv_core(),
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


def compute_cache(args, cache_path):
    print("正在按照 test.ipynb 初始化分析器...", flush=True)
    analyzer = make_analyzer(args)
    plt.close("all")

    fl0 = get_counts(analyzer, 1, 100)
    fl1 = get_counts(analyzer, 2, 100)
    analyzer.selected_idx = 0
    sodd, _ = analyzer.get_occupations()

    metadata = json.dumps(cache_metadata(args), ensure_ascii=False)
    temporary_path = cache_path.with_name(
        f".{cache_path.stem}.{os.getpid()}.temporary.npz"
    )
    try:
        np.savez_compressed(
            temporary_path,
            fl0=np.asarray(fl0),
            fl1=np.asarray(fl1),
            sodd=np.asarray(sodd),
            metadata=np.asarray(metadata),
        )
        os.replace(temporary_path, cache_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    print(f"TIFF 计数缓存已保存：{cache_path}", flush=True)


def read_cache(cache_path, expected_metadata):
    with np.load(cache_path, allow_pickle=False) as cached:
        arrays = {key: cached[key].copy() for key in ("fl0", "fl1", "sodd")}
        metadata = json.loads(str(cached["metadata"].item()))
    if metadata != expected_metadata:
        raise ValueError("缓存配置与当前计算配置不一致。")
    return arrays


def load_or_compute_cache(args, cache_path):
    expected_metadata = cache_metadata(args)
    if cache_path.is_file() and not args.refresh_cache:
        try:
            arrays = read_cache(cache_path, expected_metadata)
            print(f"已读取缓存，跳过 TIFF 处理：{cache_path}", flush=True)
            return arrays
        except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
            print(f"缓存不可用，将重新处理 TIFF：{error}", flush=True)

    if args.analysis_only:
        raise FileNotFoundError(
            f"没有可用缓存：{cache_path}。请先运行 --cache-only，或去掉 --analysis-only。"
        )
    compute_cache(args, cache_path)
    return read_cache(cache_path, expected_metadata)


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


def fit_two_gaussians(samples, max_iterations=200, tolerance=1e-6):
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if samples.size < 10 or np.ptp(samples) == 0:
        return None

    global_variance = max(float(np.var(samples)), 1e-12)
    minimum_variance = max(global_variance * 1e-6, 1e-12)
    means = np.percentile(samples, [25, 75]).astype(float)
    if np.isclose(means[0], means[1]):
        separation = max(np.sqrt(global_variance), 0.5)
        means += [-separation, separation]
    variances = np.full(2, global_variance)
    weights = np.full(2, 0.5)
    previous_likelihood = -np.inf
    converged = False

    for _ in range(max_iterations):
        log_probabilities = np.column_stack([
            np.log(max(weights[k], 1e-12))
            - 0.5 * np.log(2 * np.pi * variances[k])
            - 0.5 * (samples - means[k]) ** 2 / variances[k]
            for k in range(2)
        ])
        log_normalizer = np.logaddexp.reduce(log_probabilities, axis=1)
        responsibilities = np.exp(log_probabilities - log_normalizer[:, None])
        likelihood = float(np.sum(log_normalizer))

        component_counts = responsibilities.sum(axis=0)
        if np.any(component_counts < 1e-6):
            return None
        weights = component_counts / samples.size
        means = (responsibilities * samples[:, None]).sum(axis=0) / component_counts
        variances = (
            responsibilities * (samples[:, None] - means) ** 2
        ).sum(axis=0) / component_counts
        variances = np.maximum(variances, minimum_variance)

        if abs(likelihood - previous_likelihood) < tolerance:
            converged = True
            break
        previous_likelihood = likelihood

    order = np.argsort(means)
    means = means[order]
    variances = variances[order]
    weights = weights[order]
    fisher = float(abs(means[1] - means[0]) / np.sqrt(variances.sum()))
    return {
        "converged": converged,
        "mean_f1": float(means[0]),
        "mean_f2": float(means[1]),
        "sigma_f1": float(np.sqrt(variances[0])),
        "sigma_f2": float(np.sqrt(variances[1])),
        "weight_f1": float(weights[0]),
        "weight_f2": float(weights[1]),
        "S_fisher": fisher,
    }


def compute_scores(f2_counts, occupancy_counts):
    f2_counts = np.asarray(f2_counts, dtype=float).reshape(-1)
    occupancy_counts = np.asarray(occupancy_counts, dtype=float).reshape(-1)
    if f2_counts.size == 0 or f2_counts.size != occupancy_counts.size:
        raise ValueError("评分要求 F=2 与最终占据计数为非空且长度相同的数组。")

    occupancy_threshold = -407.0
    f2_threshold = -414.0
    lost_mask = occupancy_counts < occupancy_threshold
    retained_mask = ~lost_mask
    good_mask = retained_mask & (f2_counts >= f2_threshold)
    f1_mask = retained_mask & ~good_mask

    initial_count = int(f2_counts.size)
    good_count = int(np.count_nonzero(good_mask))
    lost_count = int(np.count_nonzero(lost_mask))
    f1_count = int(np.count_nonzero(f1_mask))
    retained_count = good_count + f1_count
    mixture = fit_two_gaussians(f2_counts[retained_mask])

    return {
        "occupancy_threshold": occupancy_threshold,
        "f2_threshold": f2_threshold,
        "initial_count": initial_count,
        "good_count": good_count,
        "lost_count": lost_count,
        "f1_like_count": f1_count,
        "S_good": good_count / initial_count,
        "loss_rate": lost_count / initial_count,
        "depump_rate": f1_count / initial_count,
        "S_purity": good_count / retained_count if retained_count else None,
        "S_fisher": mixture["S_fisher"] if mixture else None,
        "gaussian_mixture": mixture,
    }


def analyze_cache(arrays, output_dir, formats):
    fl0 = arrays["fl0"].reshape(-1, 20)
    fl1 = arrays["fl1"].reshape(-1, 20)

    save_histogram(fl0, fl1, "all_sites_histogram", output_dir, formats)
    save_scatter(
        fl0, fl1, thresx=-412, thresy=-407, title=None,
        vertical_ymax=-320, stem="all_sites_scatter",
        output_dir=output_dir, formats=formats,
    )

    sodd = arrays["sodd"]
    print(f"sodd shape: {sodd.shape}", flush=True)
    fl0 = arrays["fl0"]
    print(f"filtered fl0 shape: {fl0[np.where(sodd == 1)].shape}", flush=True)
    fl0 = fl0[np.where(sodd == 1)]
    fl1 = arrays["fl1"][np.where(sodd == 1)]

    scores = compute_scores(fl0, fl1)
    scores_path = output_dir / "scores.json"
    scores_path.write_text(
        json.dumps(scores, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(
        f"S_good={scores['S_good']:.6f}, "
        f"S_purity={scores['S_purity']}, S_fisher={scores['S_fisher']}",
        flush=True,
    )
    print(f"评分已保存：{scores_path}", flush=True)

    save_histogram(fl0, fl1, "occupied_only_histogram", output_dir, formats)
    save_scatter(
        fl0, fl1, thresx=-414, thresy=-407,
        title="f_repeat_1.6MHz_Bias_2V", vertical_ymax=-300,
        stem="occupied_only_scatter", output_dir=output_dir, formats=formats,
    )


def run(args):
    args.reference_dataset_dir = args.reference_dataset_dir or args.dataset_dir
    args.initial_index = 0
    args.lattice_size = (1, 10)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "analysis_data.npz"

    arrays = load_or_compute_cache(args, cache_path)
    if args.cache_only:
        print("缓存阶段完成，不生成图片和评分。", flush=True)
        return
    analyze_cache(arrays, output_dir, args.formats)


if __name__ == "__main__":
    run(parse_args())
