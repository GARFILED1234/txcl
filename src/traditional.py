# 暗图像增强 - 传统方法实现
# 直方图均衡化 和 Gamma矫正

import cv2
import numpy as np

def histogram_equalization(img):
    # 直方图均衡化: 对RGB三通道分别做
    # 输入: BGR图像(H,W,3), uint8
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img_hsv[:, :, 2] = cv2.equalizeHist(img_hsv[:, :, 2])
    return cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR)


def gamma_correction(img, gamma=2.2):
    # Gamma矫正: 提高暗部亮度
    # I_out = I_in ^ (1/gamma)
    img_float = img.astype(np.float32) / 255.0
    img_corrected = np.power(img_float, 1.0 / gamma)
    img_corrected = np.clip(img_corrected * 255, 0, 255).astype(np.uint8)
    return img_corrected


def clahe_enhance(img, clip_limit=2.0, grid_size=(8, 8)):
    # CLAHE: 自适应直方图均衡化
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def process_folder(input_dir, output_dir, method, **kwargs):
    # 批量处理文件夹中的图像
    import os
    os.makedirs(output_dir, exist_ok=True)

    methods = {
        'he': histogram_equalization,
        'gamma': gamma_correction,
        'clahe': clahe_enhance
    }

    for fname in os.listdir(input_dir):
        img = cv2.imread(os.path.join(input_dir, fname))
        if img is not None:
            result = methods[method](img, **kwargs)
            cv2.imwrite(os.path.join(output_dir, fname), result)
    print(f"处理完成: {len(os.listdir(output_dir))} 张图像 -> {output_dir}")
