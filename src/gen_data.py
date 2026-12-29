# 暗图像增强 - 合成数据生成
# 数据目录: data/synthetic (明确标注为合成数据)

import os
import argparse
import random
import cv2
import numpy as np

def create_random_image(size=256):
    img = np.zeros((size, size, 3), dtype=np.float32)
    x = np.linspace(0, 4 * np.pi, size)
    y = np.linspace(0, 4 * np.pi, size)
    X, Y = np.meshgrid(x, y)
    for c in range(3):
        phase = np.random.rand() * 2 * np.pi
        freq = 1 + np.random.rand() * 2
        img[:, :, c] = 0.5 + 0.3 * np.sin(freq * X + phase) * np.cos(freq * Y + phase)
    noise = np.random.randn(size, size, 3) * 0.05
    img = img + noise
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img

def simulate_low_light(img, factor=None):
    if factor is None:
        factor = 0.08 + np.random.rand() * 0.12
    low = img.astype(np.float32) * factor
    noise = np.random.randn(*img.shape).astype(np.float32) * 3
    low = low + noise
    low = np.clip(low, 0, 255).astype(np.uint8)
    return low

def clear_image_files(directory):
    os.makedirs(directory, exist_ok=True)
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in {
            ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
        }:
            os.remove(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="生成可复现的合成暗光配对数据")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    data_root = 'data/synthetic'
    for split, n in [('train', 200), ('test', 20)]:
        for sub in ['low', 'high']:
            clear_image_files(os.path.join(data_root, split, sub))
        for i in range(n):
            high = create_random_image(256)
            low = simulate_low_light(high)
            high_path = os.path.join(data_root, split, 'high', '{:04d}.png'.format(i))
            low_path = os.path.join(data_root, split, 'low', '{:04d}.png'.format(i))
            if not cv2.imwrite(high_path, high) or not cv2.imwrite(low_path, low):
                raise RuntimeError("合成图片写入失败: {}".format(i))

    print('合成数据集创建完成: {} (seed={})'.format(data_root, args.seed))
    print('训练集: {} 对'.format(len(os.listdir(os.path.join(data_root, 'train', 'low')))))
    print('测试集: {} 对'.format(len(os.listdir(os.path.join(data_root, 'test', 'low')))))
    print('')
    print('注意: 这是合成数据，仅用于代码验证。')
    print('正式实验请使用真实LOL数据集: https://daooshee.github.io/BMVC2018website/')
