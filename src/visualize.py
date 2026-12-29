# 暗图像增强 - 可视化脚本

import os, sys, cv2, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import calculate_psnr, calculate_ssim, evaluate_folder


def create_comparison_figure(low_path, enhanced_dirs, labels, output_path):
    n = len(enhanced_dirs) + 2
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))

    # 暗图原图
    low = cv2.cvtColor(cv2.imread(low_path), cv2.COLOR_BGR2RGB)
    axes[0].imshow(low)
    axes[0].set_title('暗光原图', fontsize=11)
    axes[0].axis('off')

    # GT
    gt_path = low_path.replace('low', 'high')
    if os.path.exists(gt_path):
        gt = cv2.cvtColor(cv2.imread(gt_path), cv2.COLOR_BGR2RGB)
        axes[1].imshow(gt)
        axes[1].set_title('参考图像', fontsize=11)
    axes[1].axis('off')

    # 各方法
    fname = os.path.basename(low_path)
    for i, (d, label) in enumerate(zip(enhanced_dirs, labels)):
        p = os.path.join(d, fname)
        if os.path.exists(p):
            img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            axes[i + 2].imshow(img)
        axes[i + 2].set_title(label, fontsize=11)
        axes[i + 2].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('对比图已保存: {}'.format(output_path))


def create_bar_chart(all_results, output_path):
    methods = [r['method'] for r in all_results]
    metrics = ['psnr', 'ssim', 'niqe', 'brisque']
    titles = ['PSNR (越大越好)', 'SSIM (越大越好)', 'NIQE (越小越好)', 'BRISQUE (越小越好)']
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, metric, title, color in zip(axes.flatten(), metrics, titles, colors):
        vals = [r.get(metric, 0) or 0 for r in all_results]
        bars = ax.bar(methods, vals, color=color, alpha=0.8)
        for bar, val in zip(bars, vals):
            if val:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        '{:.3f}'.format(val), ha='center', va='bottom', fontsize=8)
        ax.set_title(title, fontsize=12)
        ax.tick_params(axis='x', rotation=15)

    plt.suptitle('暗图像增强方法评价指标对比', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('柱状图已保存: {}'.format(output_path))


if __name__ == '__main__':
    os.makedirs('results/images', exist_ok=True)
    test_low = 'data/LOL/test/low'
    test_high = 'data/LOL/test/high'

    if os.path.exists(test_low) and len(os.listdir(test_low)) > 0:
        first_img = os.path.join(test_low, os.listdir(test_low)[0])
        output_base = 'results/images'

        dirs = ['histogram_eq', 'gamma', 'clahe', 'zerodce', 'improved_zerodce']
        labels = ['直方图均衡化', 'Gamma矫正', 'CLAHE', 'Zero-DCE', '改进Zero-DCE']
        valid_dirs = []
        valid_labels = []
        for d, l in zip(dirs, labels):
            full = os.path.join(output_base, d)
            if os.path.exists(full):
                valid_dirs.append(full)
                valid_labels.append(l)

        if valid_dirs:
            create_comparison_figure(first_img, valid_dirs, valid_labels,
                                     'results/images/comparison.png')

            # 柱状图
            all_r = []
            for d, l in zip(dirs, labels):
                full = os.path.join(output_base, d)
                if os.path.exists(full):
                    r = evaluate_folder(full, test_high, l)
                    all_r.append(r)
            create_bar_chart(all_r, 'results/images/metrics_bar.png')
