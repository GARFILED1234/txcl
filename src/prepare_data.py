# 暗图像增强 - 数据准备脚本
# 如果没有LOL数据集，使用合成数据进行训练和测试
# 从常规图像中模拟暗光效果

import os
import cv2
import numpy as np

def simulate_low_light(img, darkness_factor=0.15):
    # 模拟暗光效果: 降低亮度 + 添加噪声
    img_float = img.astype(np.float32)

    # 降低亮度 (Gamma变换反向)
    low_light = img_float * darkness_factor

    # 添加少量高斯噪声模拟暗光噪声
    noise = np.random.randn(*img.shape).astype(np.float32) * 8
    low_light = low_light + noise

    low_light = np.clip(low_light, 0, 255).astype(np.uint8)
    return low_light


def create_synthetic_dataset(source_dir, output_dir, n_train=200, n_test=20, img_size=256):
    # 从普通图像创建合成暗光数据集
    # source_dir: 包含正常亮度图像的目录

    os.makedirs(os.path.join(output_dir, 'train', 'low'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'train', 'high'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'test', 'low'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'test', 'high'), exist_ok=True)

    images = [f for f in os.listdir(source_dir)
              if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    if len(images) == 0:
        print('源目录中没有图像文件!')
        return

    print(f'找到 {len(images)} 张图像')

    # 随机打乱
    np.random.shuffle(images)

    for i, fname in enumerate(images[:n_train + n_test]):
        img = cv2.imread(os.path.join(source_dir, fname))
        if img is None:
            continue

        # 裁剪居中正方形
        h, w = img.shape[:2]
        size = min(h, w)
        y = (h - size) // 2
        x = (w - size) // 2
        img_crop = img[y:y+size, x:x+size]
        img_crop = cv2.resize(img_crop, (img_size, img_size))

        if i < n_train:
            split = 'train'
        else:
            split = 'test'

        # 保存正常亮度图 (GT)
        cv2.imwrite(os.path.join(output_dir, split, 'high', f'{i:04d}.png'), img_crop)

        # 生成并保存暗光图
        low = simulate_low_light(img_crop, darkness_factor=0.12 + np.random.rand() * 0.08)
        cv2.imwrite(os.path.join(output_dir, split, 'low', f'{i:04d}.png'), low)

    print(f'合成数据集创建完成!')
    print(f'  训练集: {n_train} 对')
    print(f'  测试集: {n_test} 对')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='',
                        help='包含正常图片的源目录')
    parser.add_argument('--output', type=str, default='data/LOL')
    parser.add_argument('--n_train', type=int, default=200)
    parser.add_argument('--n_test', type=int, default=20)
    args = parser.parse_args()

    if args.source and os.path.isdir(args.source):
        create_synthetic_dataset(args.source, args.output,
                                 args.n_train, args.n_test)
    else:
        print('使用方法:')
        print('  python prepare_data.py --source <正常图片目录> --output data/LOL')
        print('')
        print('如果没有图片，可以使用以下来源:')
        print('  1. BSD500数据集: https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/')
        print('  2. DIV2K数据集 (前200张): https://data.vision.ee.ethz.ch/cvl/DIV2K/')
        print('  3. 任意自然图像文件夹')
        print('')
        print('或者直接下载LOL数据集:')
        print('  https://daooshee.github.io/BMVC2018website/')
