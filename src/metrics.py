# 暗图像增强 - 评价指标
# PSNR/SSIM为标准指标，MSCN标准差和梯度统计量为自定义指标

import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from common import list_image_files, check_data_pairing


def calculate_psnr(img1, img2):
    return psnr(img1, img2, data_range=255)


def calculate_ssim(img1, img2):
    return ssim(img1, img2, channel_axis=2, data_range=255)


def calculate_mscn_std(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    kernel = np.ones((7, 7)) / 49
    mu = cv2.filter2D(gray, -1, kernel)
    sigma = np.sqrt(np.abs(cv2.filter2D(gray * gray, -1, kernel) - mu * mu))
    mscn = (gray - mu) / (sigma + 1)
    return float(np.std(mscn))


def calculate_gradient_statistic(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    gx = cv2.filter2D(gray, -1, kx)
    gy = cv2.filter2D(gray, -1, ky)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(np.mean(mag) / (np.std(mag) + 1))


def calculate_mean_brightness(img):
    return float(np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))


def evaluate_folder(enhanced_dir, high_dir, method_name="", expected_files=None):
    # 严格评价：文件缺失、额外结果、读取失败、尺寸不一致均直接报错
    enhanced_files = set(list_image_files(enhanced_dir))
    gt_files = set(list_image_files(high_dir))
    if expected_files is None:
        expected_files = sorted(gt_files)
    else:
        expected_files = sorted(expected_files)
    expected_set = set(expected_files)
    if enhanced_files != expected_set:
        missing = sorted(expected_set - enhanced_files)
        extra = sorted(enhanced_files - expected_set)
        raise FileNotFoundError(
            "{} 结果不完整: 缺失{}个 额外{}个. 缺失示例:{} 额外示例:{}".format(
                method_name, len(missing), len(extra), missing[:3], extra[:3]))
    if gt_files != expected_set:
        raise FileNotFoundError("GT文件集合与预期评价集合不一致")

    values = {"psnr": [], "ssim": [], "mscn_std": [], "grad_stat": [], "brightness": []}
    for fname in expected_files:
        enh = cv2.imread(os.path.join(enhanced_dir, fname))
        gt = cv2.imread(os.path.join(high_dir, fname))
        if enh is None or gt is None:
            raise RuntimeError("评价图片读取失败: {}".format(fname))
        if enh.shape != gt.shape:
            raise ValueError(
                "评价图片尺寸不一致: {} 增强{} GT{}".format(fname, enh.shape, gt.shape))
        values["psnr"].append(calculate_psnr(enh, gt))
        values["ssim"].append(calculate_ssim(enh, gt))
        values["mscn_std"].append(calculate_mscn_std(enh))
        values["grad_stat"].append(calculate_gradient_statistic(enh))
        values["brightness"].append(calculate_mean_brightness(enh))
    if not expected_files:
        raise ValueError("评价样本数为0")
    avg = {key: float(np.mean(vals)) for key, vals in values.items()}
    avg["method"] = method_name
    avg["count"] = len(expected_files)
    return avg


def print_results(all_results):
    print("")
    print("=" * 88)
    print("{:20s} {:>8s} {:>8s} {:>10s} {:>10s} {:>10s} {:>6s}".format(
        "方法", "PSNR", "SSIM", "MSCNstd", "GradStat", "亮度", "数量"))
    print("-" * 88)
    for r in all_results:
        print("{:20s} {:8.2f} {:8.4f} {:10.4f} {:10.4f} {:10.1f} {:6d}".format(
            r["method"], r["psnr"], r["ssim"], r["mscn_std"],
            r["grad_stat"], r["brightness"], r["count"]))
    print("=" * 88)
    print("PSNR/SSIM越大越好；MSCNstd/GradStat为自定义指标，不是标准NIQE/BRISQUE")
