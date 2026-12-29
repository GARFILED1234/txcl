# 暗图像增强 - 快速评价（与 metrics.py 指标名一致）

import os, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import calculate_psnr, calculate_ssim, calculate_mscn_std, calculate_gradient_statistic, calculate_mean_brightness

test_high = 'data/synthetic/test/high'
if not os.path.exists(test_high):
    test_high = 'data/LOL/test/high'

results_root = 'results/images'
methods = {
    'histogram_eq': '直方图均衡化',
    'gamma': 'Gamma矫正(2.2)',
    'gamma_1.5': 'Gamma矫正(1.5)',
    'gamma_3.0': 'Gamma矫正(3.0)',
    'clahe': 'CLAHE(2.0)',
    'clahe_4.0': 'CLAHE(4.0)',
    'zerodce': 'Zero-DCE',
    'improved_zerodce': '改进Zero-DCE',
}

print('=' * 80)
print('{:20s} {:>8s} {:>8s} {:>10s} {:>10s} {:>10s}'.format(
    '方法', 'PSNR', 'SSIM', 'MSCNstd', 'GradStat', '亮度'))
print('-' * 80)

for dir_name, display_name in methods.items():
    enhanced_dir = os.path.join(results_root, dir_name)
    if not os.path.exists(enhanced_dir):
        continue
    psnr_l, ssim_l, mscn_l, grad_l, bri_l = [], [], [], [], []
    for fname in os.listdir(enhanced_dir):
        enh = cv2.imread(os.path.join(enhanced_dir, fname))
        gt_path = os.path.join(test_high, fname)
        if enh is None:
            continue
        if os.path.exists(gt_path):
            gt = cv2.imread(gt_path)
            if enh.shape == gt.shape:
                psnr_l.append(calculate_psnr(enh, gt))
                ssim_l.append(calculate_ssim(enh, gt))
        mscn_l.append(calculate_mscn_std(enh))
        grad_l.append(calculate_gradient_statistic(enh))
        bri_l.append(calculate_mean_brightness(enh))

    def avg(lst):
        return np.mean(lst) if lst else 0
    print('{:20s} {:8.2f} {:8.4f} {:10.4f} {:10.4f} {:10.1f}'.format(
        display_name, avg(psnr_l), avg(ssim_l), avg(mscn_l), avg(grad_l), avg(bri_l)))

print('=' * 80)
print('PSNR/SSIM: 越大越好 | MSCNstd/GradStat: 越小越好')
print('MSCNstd: MSCN系数标准差(自实现) | GradStat: 梯度统计量(自实现)')
