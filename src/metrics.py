# 暗图像增强 - 评价指标（修复版）
# 标注 NIQE/BRISQUE 为简化实现

import cv2
import numpy as np
import os
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


def calculate_psnr(img1, img2):
    # 标准PSNR，有参考，越大越好
    return psnr(img1, img2, data_range=255)


def calculate_ssim(img1, img2):
    # 标准SSIM，有参考，越接近1越好
    return ssim(img1, img2, channel_axis=2, data_range=255)


def calculate_niqe_simplified(img):
    # 简化NIQE（非标准实现！仅用于课程实验内部对比）
    # 基于MSCN系数统计，值越小越好
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    kernel = np.ones((7, 7)) / 49
    mu = cv2.filter2D(gray, -1, kernel)
    sigma = np.sqrt(np.abs(cv2.filter2D(gray * gray, -1, kernel) - mu * mu))
    mscn = (gray - mu) / (sigma + 1)
    return float(np.std(mscn))


def calculate_brisque_simplified(img):
    # 简化BRISQUE（非标准实现！仅用于课程实验内部对比）
    # 基于梯度统计，值越小越好
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    gx = cv2.filter2D(gray, -1, kx)
    gy = cv2.filter2D(gray, -1, ky)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(np.mean(mag) / (np.std(mag) + 1))


def evaluate_folder(enhanced_dir, high_dir=None, method_name=''):
    results = {'psnr': [], 'ssim': [], 'niqe_simple': [], 'brisque_simple': []}
    fnames = sorted(os.listdir(enhanced_dir))
    for fname in fnames:
        enh = cv2.imread(os.path.join(enhanced_dir, fname))
        if enh is None:
            continue
        if high_dir:
            gt_path = os.path.join(high_dir, fname)
            if os.path.exists(gt_path):
                gt = cv2.imread(gt_path)
                results['psnr'].append(calculate_psnr(enh, gt))
                results['ssim'].append(calculate_ssim(enh, gt))
        results['niqe_simple'].append(calculate_niqe_simplified(enh))
        results['brisque_simple'].append(calculate_brisque_simplified(enh))

    avg = {}
    for k in results:
        if results[k]:
            avg[k] = np.mean(results[k])
    avg['method'] = method_name
    return avg


def print_results(all_results):
    print('')
    print('=' * 80)
    print('{:20s} {:>10s} {:>10s} {:>12s} {:>14s}'.format(
        '方法', 'PSNR', 'SSIM', 'NIQE(简化)', 'BRISQUE(简化)'))
    print('-' * 80)
    for r in all_results:
        psnr_s = '{:.2f}'.format(r.get('psnr', 0)) if r.get('psnr') else 'N/A'
        ssim_s = '{:.4f}'.format(r.get('ssim', 0)) if r.get('ssim') else 'N/A'
        niqe_s = '{:.4f}'.format(r.get('niqe_simple', 0)) if r.get('niqe_simple') else 'N/A'
        brisque_s = '{:.4f}'.format(r.get('brisque_simple', 0)) if r.get('brisque_simple') else 'N/A'
        print('{:20s} {:>10s} {:>10s} {:>12s} {:>14s}'.format(
            r.get('method', ''), psnr_s, ssim_s, niqe_s, brisque_s))
    print('=' * 80)
    print('PSNR/SSIM: 越大越好 | NIQE(简化)/BRISQUE(简化): 越小越好')
    print('注意: NIQE和BRISQUE为简化实现，仅用于课程实验内部对比')
