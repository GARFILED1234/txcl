# 暗图像增强 - 可视化

import os, sys, cv2, numpy as np, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import evaluate_folder
from common import resolve_data_root, check_data_pairing

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


def list_image_files(directory):
    return sorted(f for f in os.listdir(directory)
                  if os.path.splitext(f)[1].lower() in IMG_EXTS)


def resolve_test_root():
    return resolve_data_root(None, "test")


def check_test_pairing(low_dir, high_dir):
    return check_data_pairing(low_dir, high_dir, min_pairs=1)


def read_image_checked(path):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError('无法读取图片: {}'.format(path))
    return img


def create_comparison_figure(low_path, high_path, enhanced_dirs, labels, output_path):
    n = len(enhanced_dirs) + 2
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4))
    low = cv2.cvtColor(read_image_checked(low_path), cv2.COLOR_BGR2RGB)
    axes[0].imshow(low); axes[0].set_title("暗光原图", fontsize=10); axes[0].axis("off")
    if os.path.exists(high_path):
        axes[1].imshow(cv2.cvtColor(read_image_checked(high_path), cv2.COLOR_BGR2RGB))
        axes[1].set_title("参考图像(GT)", fontsize=10)
    axes[1].axis("off")
    fname = os.path.basename(low_path)
    for i, (d, label) in enumerate(zip(enhanced_dirs, labels)):
        p = os.path.join(d, fname)
        if os.path.exists(p):
            axes[i + 2].imshow(cv2.cvtColor(read_image_checked(p), cv2.COLOR_BGR2RGB))
        axes[i + 2].set_title(label, fontsize=10); axes[i + 2].axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight"); plt.close()
    print("对比图: {}".format(output_path))


def create_bar_chart(all_results, output_path):
    methods = [r["method"] for r in all_results]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    metric_groups = [
        ("psnr", "PSNR (dB, 越大越好)", "#2196F3"),
        ("ssim", "SSIM (越大越好)", "#4CAF50"),
        ("mscn_std", "MSCN标准差 (越小越好)", "#FF9800"),
        ("grad_stat", "梯度统计量 (越小越好)", "#F44336"),
        ("brightness", "平均亮度", "#9C27B0"),
    ]
    for ax, (metric, title, color) in zip(axes.flatten()[:5], metric_groups):
        vals = [r.get(metric, 0) or 0 for r in all_results]
        bars = ax.bar(range(len(methods)), vals, color=color, alpha=0.85)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=7)
        for bar, val in zip(bars, vals):
            if val:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        "{:.3f}".format(val), ha="center", va="bottom", fontsize=6)
        ax.set_title(title, fontsize=11)
    axes[1, 2].axis("off")
    plt.suptitle("暗图像增强方法评价指标对比", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight"); plt.close()
    print("柱状图: {}".format(output_path))


def create_training_curve(history_path, output_path):
    if not os.path.exists(history_path):
        print("  跳过(无历史): {}".format(history_path))
        return
    with open(history_path, "r") as f:
        h = json.load(f)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(h["epoch"], h["train_loss"], "b-", label="训练Loss")
    ax1.plot(h["epoch"], h["val_loss"], "r-", label="验证Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("训练/验证 Loss"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(h["epoch"], h.get("val_psnr", []), "g-", label="验证PSNR")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("PSNR (dB)")
    ax2.set_title("验证 PSNR"); ax2.grid(True, alpha=0.3)
    if h.get("val_ssim"):
        ax2b = ax2.twinx()
        ax2b.plot(h["epoch"], h["val_ssim"], "m--", label="验证SSIM")
        ax2b.set_ylabel("SSIM")
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight"); plt.close()
    print("训练曲线: {}".format(output_path))


def create_ablation_chart(results_path, output_path):
    if not os.path.exists(results_path):
        print("  跳过(无消融结果): {}".format(results_path))
        return
    with open(results_path, "r") as f:
        results = json.load(f)
    names = [r["name"] for r in results]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    psnr_vals = [r["psnr"] for r in results]
    axes[0].bar(names, psnr_vals, color=["#9E9E9E", "#4CAF50", "#2196F3", "#FF9800"])
    for i, v in enumerate(psnr_vals):
        axes[0].text(i, v + 0.1, "{:.2f}".format(v), ha="center", fontsize=9)
    axes[0].set_title("PSNR (dB)")
    ssim_vals = [r["ssim"] for r in results]
    axes[1].bar(names, ssim_vals, color=["#9E9E9E", "#4CAF50", "#2196F3", "#FF9800"])
    for i, v in enumerate(ssim_vals):
        axes[1].text(i, v + 0.005, "{:.4f}".format(v), ha="center", fontsize=9)
    axes[1].set_title("SSIM")
    params = [r["params"] for r in results]
    times = [r["time_ms"] for r in results]
    x = range(len(names))
    axes[2].bar(x, params, alpha=0.7, label="参数量", color="#607D8B")
    ax2b = axes[2].twinx()
    ax2b.plot(x, times, "ro-", label="推理时间(ms)")
    for i, t in enumerate(times):
        ax2b.text(i, t + 1, "{:.1f}".format(t), ha="center", fontsize=8, color="red")
    axes[2].set_title("参数量 & 推理时间")
    axes[2].set_xticks(x); axes[2].set_xticklabels(names, rotation=10, fontsize=8)
    lines1, labels1 = axes[2].get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    axes[2].legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7)
    plt.suptitle("消融实验结果", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight"); plt.close()
    print("消融图: {}".format(output_path))


if __name__ == "__main__":
    os.makedirs("results/images", exist_ok=True)
    data_root = resolve_test_root()
    test_low = os.path.join(data_root, "test", "low")
    test_high = os.path.join(data_root, "test", "high")
    fnames = check_test_pairing(test_low, test_high)
    print("数据: {}  测试配对: {} 对".format(data_root, len(fnames)))
    config_path = os.path.join("results", "experiment_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError("缺少实验配置，请先运行 python src/main.py")
    with open(config_path, "r", encoding="utf-8") as f:
        experiment = json.load(f)
    if experiment.get("data_root") != os.path.abspath(data_root) or experiment.get("test_count") != len(fnames) or experiment.get("test_files") != list(fnames):
        raise RuntimeError("实验配置与当前数据集不一致，请重新运行 python src/main.py")
    if data_root == "data/synthetic":
        print("注意: 合成数据仅用于代码验证")

    output_base = "results/images"
    dirs = ["histogram_eq", "gamma", "gamma_1.5", "gamma_3.0", "clahe", "clahe_4.0", "zerodce", "improved_zerodce"]
    labels = ["直方图均衡化", "Gamma(2.2)", "Gamma(1.5)", "Gamma(3.0)", "CLAHE(2.0)", "CLAHE(4.0)", "Zero-DCE", "改进Zero-DCE"]
    valid_dirs, valid_labels = [], []
    configured_methods = set(experiment.get("methods", []))
    for d, l in zip(dirs, labels):
        if l not in configured_methods:
            continue
        full = os.path.join(output_base, d)
        if os.path.isdir(full) and len(list_image_files(full)) > 0:
            valid_dirs.append(full); valid_labels.append(l)

    if valid_dirs:
        first_img = os.path.join(test_low, fnames[0])
        first_gt = os.path.join(test_high, fnames[0])
        create_comparison_figure(first_img, first_gt, valid_dirs, valid_labels,
                                 "results/images/comparison.png")
        all_r = [evaluate_folder(d, test_high, l, expected_files=fnames)
                 for d, l in zip(valid_dirs, valid_labels)]
        create_bar_chart(all_r, "results/images/metrics_bar.png")

    # 自动发现所有 seed 目录下的训练历史
    for m in ["zerodce", "improved_zerodce"]:
        model_dir = os.path.join("models", m)
        if not os.path.exists(model_dir):
            continue
        for seed_dir in sorted(os.listdir(model_dir)):
            hist_path = os.path.join(model_dir, seed_dir, "history.json")
            if os.path.exists(hist_path):
                out_path = "results/images/{}_{}_curve.png".format(m, seed_dir)
                create_training_curve(hist_path, out_path)

    create_ablation_chart(
        os.path.join("models", "ablation", "seed_42", "results.json"),
        "results/images/ablation.png")
