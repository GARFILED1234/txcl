# 暗图像增强 - 可视化（修复版）
# 修复2: 训练曲线路径正确带占位符

import os, sys, cv2, numpy as np, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import evaluate_folder


def create_comparison_figure(low_path, enhanced_dirs, labels, output_path):
    n = len(enhanced_dirs) + 2
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4))
    low = cv2.cvtColor(cv2.imread(low_path), cv2.COLOR_BGR2RGB)
    axes[0].imshow(low); axes[0].set_title('暗光原图', fontsize=10); axes[0].axis('off')
    gt_path = low_path.replace('low', 'high')
    if os.path.exists(gt_path):
        axes[1].imshow(cv2.cvtColor(cv2.imread(gt_path), cv2.COLOR_BGR2RGB))
        axes[1].set_title('参考图像(GT)', fontsize=10)
    axes[1].axis('off')
    fname = os.path.basename(low_path)
    for i, (d, label) in enumerate(zip(enhanced_dirs, labels)):
        p = os.path.join(d, fname)
        if os.path.exists(p):
            axes[i + 2].imshow(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
        axes[i + 2].set_title(label, fontsize=10); axes[i + 2].axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight'); plt.close()
    print('对比图: {}'.format(output_path))


def create_bar_chart(all_results, output_path):
    methods = [r['method'] for r in all_results]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    metric_groups = [
        ('psnr', 'PSNR (dB, 越大越好)', '#2196F3'),
        ('ssim', 'SSIM (越大越好)', '#4CAF50'),
        ('mscn_std', 'MSCN标准差 (越小越好)', '#FF9800'),
        ('grad_stat', '梯度统计量 (越小越好)', '#F44336'),
        ('brightness', '平均亮度', '#9C27B0'),
    ]
    for ax, (metric, title, color) in zip(axes.flatten()[:5], metric_groups):
        vals = [r.get(metric, 0) or 0 for r in all_results]
        bars = ax.bar(range(len(methods)), vals, color=color, alpha=0.85)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=20, ha='right', fontsize=7)
        for bar, val in zip(bars, vals):
            if val:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        '{:.3f}'.format(val), ha='center', va='bottom', fontsize=6)
        ax.set_title(title, fontsize=11)
    axes[1, 2].axis('off')
    plt.suptitle('暗图像增强方法评价指标对比', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight'); plt.close()
    print('柱状图: {}'.format(output_path))


def create_training_curve(history_path, output_path):
    if not os.path.exists(history_path):
        print('  跳过(无历史): {}'.format(history_path))
        return
    with open(history_path, 'r') as f:
        h = json.load(f)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(h['epoch'], h['train_loss'], 'b-', label='训练Loss')
    ax1.plot(h['epoch'], h['val_loss'], 'r-', label='验证Loss')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
    ax1.set_title('训练/验证 Loss'); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(h['epoch'], h.get('val_psnr', []), 'g-', label='验证PSNR')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('PSNR (dB)')
    ax2.set_title('验证 PSNR'); ax2.grid(True, alpha=0.3)
    if h.get('val_ssim'):
        ax2b = ax2.twinx()
        ax2b.plot(h['epoch'], h['val_ssim'], 'm--', label='验证SSIM')
        ax2b.set_ylabel('SSIM')
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc='lower right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight'); plt.close()
    print('训练曲线: {}'.format(output_path))


def create_ablation_chart(results_path, output_path):
    if not os.path.exists(results_path):
        print('  跳过(无消融结果): {}'.format(results_path))
        return
    with open(results_path, 'r') as f:
        results = json.load(f)
    names = [r['name'] for r in results]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    psnr_vals = [r['psnr'] for r in results]
    axes[0].bar(names, psnr_vals, color=['#9E9E9E', '#4CAF50', '#2196F3', '#FF9800'])
    for i, v in enumerate(psnr_vals):
        axes[0].text(i, v + 0.1, '{:.2f}'.format(v), ha='center', fontsize=9)
    axes[0].set_title('PSNR (dB)')
    ssim_vals = [r['ssim'] for r in results]
    axes[1].bar(names, ssim_vals, color=['#9E9E9E', '#4CAF50', '#2196F3', '#FF9800'])
    for i, v in enumerate(ssim_vals):
        axes[1].text(i, v + 0.005, '{:.4f}'.format(v), ha='center', fontsize=9)
    axes[1].set_title('SSIM')
    params = [r['params'] for r in results]
    times = [r['time_ms'] for r in results]
    x = range(len(names))
    axes[2].bar(x, params, alpha=0.7, label='参数量', color='#607D8B')
    ax2b = axes[2].twinx()
    ax2b.plot(x, times, 'ro-', label='推理时间(ms)')
    for i, t in enumerate(times):
        ax2b.text(i, t + 1, '{:.1f}'.format(t), ha='center', fontsize=8, color='red')
    axes[2].set_title('参数量 & 推理时间')
    axes[2].set_xticks(x); axes[2].set_xticklabels(names, rotation=10, fontsize=8)
    lines1, labels1 = axes[2].get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    axes[2].legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=7)
    plt.suptitle('消融实验结果', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight'); plt.close()
    print('消融图: {}'.format(output_path))


def select_data_root():
    if os.path.exists("data/LOL/test/low") and len(os.listdir("data/LOL/test/low")) > 0:
        print("使用: data/LOL")
        return "data/LOL"
    if os.path.exists("data/synthetic/test/low") and len(os.listdir("data/synthetic/test/low")) > 0:
        print("使用: data/synthetic (合成数据)")
        return "data/synthetic"
    return None


if __name__ == '__main__':
    os.makedirs('results/images', exist_ok=True)

    data_root = select_data_root()
    if data_root is None:
        print('无测试数据! python src/gen_data.py'); exit(1)

    test_low = os.path.join(data_root, 'test', 'low')
    test_high = os.path.join(data_root, 'test', 'high')

    output_base = 'results/images'
    dirs = ['histogram_eq', 'gamma', 'clahe', 'zerodce', 'improved_zerodce']
    labels = ['直方图均衡化', 'Gamma矫正', 'CLAHE', 'Zero-DCE', '改进Zero-DCE']

    valid_dirs, valid_labels = [], []
    for d, l in zip(dirs, labels):
        full = os.path.join(output_base, d)
        if os.path.exists(full):
            valid_dirs.append(full); valid_labels.append(l)

    if valid_dirs:
        first_img = os.path.join(test_low, os.listdir(test_low)[0])
        create_comparison_figure(first_img, valid_dirs, valid_labels,
                                 'results/images/comparison.png')
        all_r = [evaluate_folder(d, test_high, l) for d, l in zip(valid_dirs, valid_labels)]
        create_bar_chart(all_r, 'results/images/metrics_bar.png')

    # 训练曲线: 修复--每个模型读自己的history
    # 自动发现所有可用的训练历史
    for m in ['zerodce', 'improved_zerodce']:
        model_dir = os.path.join('models', m)
        if not os.path.exists(model_dir): continue
        for seed_dir in sorted(os.listdir(model_dir)):
            hist_path = os.path.join(model_dir, seed_dir, 'history.json')
            if os.path.exists(hist_path):
                out_path = 'results/images/{}_{}_curve.png'.format(m, seed_dir)
                create_training_curve(hist_path, out_path)