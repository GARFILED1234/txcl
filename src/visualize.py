# 暗图像增强 - 可视化脚本（修复版）

import os, sys, cv2, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import calculate_psnr, calculate_ssim, evaluate_folder


def create_comparison_figure(low_path, enhanced_dirs, labels, output_path):
    n = len(enhanced_dirs) + 2  # 暗图 + GT + 各方法
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4))

    # 暗图
    low = cv2.cvtColor(cv2.imread(low_path), cv2.COLOR_BGR2RGB)
    axes[0].imshow(low)
    axes[0].set_title('暗光原图', fontsize=10)
    axes[0].axis('off')

    # GT
    gt_path = low_path.replace('low', 'high')
    if os.path.exists(gt_path):
        gt = cv2.cvtColor(cv2.imread(gt_path), cv2.COLOR_BGR2RGB)
        axes[1].imshow(gt)
        axes[1].set_title('参考图像(GT)', fontsize=10)
    axes[1].axis('off')

    # 各方法
    fname = os.path.basename(low_path)
    for i, (d, label) in enumerate(zip(enhanced_dirs, labels)):
        p = os.path.join(d, fname)
        if os.path.exists(p):
            img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            axes[i + 2].imshow(img)
        axes[i + 2].set_title(label, fontsize=10)
        axes[i + 2].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('对比图已保存: {}'.format(output_path))


def create_bar_chart(all_results, output_path):
    methods = [r['method'] for r in all_results]
    metrics = ['psnr', 'ssim', 'niqe_simple', 'brisque_simple']
    titles = ['PSNR (越大越好)', 'SSIM (越大越好)',
              'NIQE简化版 (越小越好)', 'BRISQUE简化版 (越小越好)']
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, metric, title, color in zip(axes.flatten(), metrics, titles, colors):
        vals = [r.get(metric, 0) or 0 for r in all_results]
        bars = ax.bar(range(len(methods)), vals, color=color, alpha=0.85)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=20, ha='right', fontsize=8)
        for bar, val in zip(bars, vals):
            if val:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        '{:.3f}'.format(val), ha='center', va='bottom', fontsize=7)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(title)

    plt.suptitle('暗图像增强方法评价指标对比', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('柱状图已保存: {}'.format(output_path))


def create_training_curve(history_path, output_path):
    # 绘制训练曲线
    import json
    if not os.path.exists(history_path):
        print('训练历史文件不存在: {}'.format(history_path))
        return
    with open(history_path, 'r') as f:
        history = json.load(f)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(history['epoch'], history['train_loss'], 'b-', label='训练Loss')
    ax.plot(history['epoch'], history['val_loss'], 'r-', label='验证Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('训练过程曲线')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('训练曲线已保存: {}'.format(output_path))


if __name__ == '__main__':
    os.makedirs('results/images', exist_ok=True)

    # 自动检测数据路径
    for data_root in ['data/synthetic', 'data/LOL']:
        test_low = os.path.join(data_root, 'test', 'low')
        test_high = os.path.join(data_root, 'test', 'high')
        if os.path.exists(test_low) and len(os.listdir(test_low)) > 0:
            break

    if not os.path.exists(test_low):
        print('没有测试数据! 请先运行: python src/gen_data.py')
        exit(1)

    first_img = os.path.join(test_low, os.listdir(test_low)[0])
    output_base = 'results/images'

    # 生成对比图
    dirs = ['histogram_eq', 'gamma', 'clahe', 'zerodce', 'improved_zerodce']
    labels = ['直方图均衡化', 'Gamma矫正(2.2)', 'CLAHE(2.0)',
              'Zero-DCE', '改进Zero-DCE']
    valid_dirs, valid_labels = [], []
    for d, l in zip(dirs, labels):
        full = os.path.join(output_base, d)
        if os.path.exists(full):
            valid_dirs.append(full)
            valid_labels.append(l)

    if valid_dirs:
        create_comparison_figure(first_img, valid_dirs, valid_labels,
                                 'results/images/comparison.png')

        all_r = []
        for d, l in zip(dirs, labels):
            full = os.path.join(output_base, d)
            if os.path.exists(full):
                r = evaluate_folder(full, test_high, l)
                all_r.append(r)
        create_bar_chart(all_r, 'results/images/metrics_bar.png')

    # 生成训练曲线
    for model_name in ['zerodce', 'improved_zerodce']:
        hist_path = 'models/{}_history.json'.format(model_name)
        if os.path.exists(hist_path):
            create_training_curve(hist_path,
                                  'results/images/{}_curve.png'.format(model_name))
