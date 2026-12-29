# 暗图像增强 - 评价指标（最终版）
# 标准PSNR/SSIM + 自实现的无参考指标（非标准NIQE/BRISQUE）

import cv2
import numpy as np
import os
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


def calculate_psnr(img1, img2):
    # 标准PSNR (dB), 有参考, 越大越好
    return psnr(img1, img2, data_range=255)


def calculate_ssim(img1, img2):
    # 标准SSIM [0,1], 有参考, 越接近1越好
    return ssim(img1, img2, channel_axis=2, data_range=255)


def calculate_mscn_std(img):
    # MSCN系数标准差, 无参考, 越小越好
    # 反映图像自然度的统计量，非标准NIQE
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    kernel = np.ones((7, 7)) / 49
    mu = cv2.filter2D(gray, -1, kernel)
    sigma = np.sqrt(np.abs(cv2.filter2D(gray * gray, -1, kernel) - mu * mu))
    mscn = (gray - mu) / (sigma + 1)
    return float(np.std(mscn))


def calculate_gradient_statistic(img):
    # 梯度统计量, 无参考, 越小越好
    # 基于梯度幅值均值和标准差的比值，非标准BRISQUE
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    gx = cv2.filter2D(gray, -1, kx)
    gy = cv2.filter2D(gray, -1, ky)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(np.mean(mag) / (np.std(mag) + 1))


def calculate_mean_brightness(img):
    # 平均亮度, 衡量增强程度
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def evaluate_folder(enhanced_dir, high_dir=None, method_name=''):
    results = {
        'psnr': [], 'ssim': [],
        'mscn_std': [], 'grad_stat': [], 'brightness': []
    }
    fnames = sorted(os.listdir(enhanced_dir))
    for fname in fnames:
        enh = cv2.imread(os.path.join(enhanced_dir, fname))
        if enh is None:
            continue
        if high_dir:
            gt_path = os.path.join(high_dir, fname)
            if os.path.exists(gt_path):
                gt = cv2.imread(gt_path)
                if enh.shape == gt.shape:
                    results['psnr'].append(calculate_psnr(enh, gt))
                    results['ssim'].append(calculate_ssim(enh, gt))
        results['mscn_std'].append(calculate_mscn_std(enh))
        results['grad_stat'].append(calculate_gradient_statistic(enh))
        results['brightness'].append(calculate_mean_brightness(enh))

    avg = {}
    for k in results:
        if results[k]:
            avg[k] = np.mean(results[k])
    avg['method'] = method_name
    avg['count'] = len(results['psnr']) if results['psnr'] else len(results['mscn_std'])
    return avg


def print_results(all_results):
    print('')
    print('=' * 80)
    print('{:20s} {:>8s} {:>8s} {:>10s} {:>10s} {:>10s}'.format(
        '方法', 'PSNR', 'SSIM', 'MSCNstd', 'GradStat', '亮度'))
    print('-' * 80)
    for r in all_results:
        psnr_s = '{:.2f}'.format(r.get('psnr', 0)) if r.get('psnr') else 'N/A'
        ssim_s = '{:.4f}'.format(r.get('ssim', 0)) if r.get('ssim') else 'N/A'
        mscn_s = '{:.4f}'.format(r.get('mscn_std', 0)) if r.get('mscn_std') else 'N/A'
        grad_s = '{:.4f}'.format(r.get('grad_stat', 0)) if r.get('grad_stat') else 'N/A'
        bri_s = '{:.1f}'.format(r.get('brightness', 0)) if r.get('brightness') else 'N/A'
        print('{:20s} {:>8s} {:>8s} {:>10s} {:>10s} {:>10s}'.format(
            r.get('method', ''), psnr_s, ssim_s, mscn_s, grad_s, bri_s))
    print('=' * 80)
    print('PSNR/SSIM: 越大越好 | MSCNstd/GradStat: 越小越好')
    print('MSCNstd: MSCN系数标准差(自实现) | GradStat: 梯度统计量(自实现)')
    print('注意: MSCNstd和GradStat为自实现无参考指标，非标准NIQE/BRISQUE')
