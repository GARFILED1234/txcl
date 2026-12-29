# 暗图像增强 - 合成数据生成
# 数据目录: data/synthetic (明确标注为合成数据)

import os, cv2, numpy as np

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

if __name__ == '__main__':
    data_root = 'data/synthetic'
    for split, n in [('train', 200), ('test', 20)]:
        for sub in ['low', 'high']:
            os.makedirs(os.path.join(data_root, split, sub), exist_ok=True)
        for i in range(n):
            high = create_random_image(256)
            low = simulate_low_light(high)
            cv2.imwrite(os.path.join(data_root, split, 'high', '{:04d}.png'.format(i)), high)
            cv2.imwrite(os.path.join(data_root, split, 'low', '{:04d}.png'.format(i)), low)

    print('合成数据集创建完成: {}'.format(data_root))
    print('训练集: {} 对'.format(len(os.listdir(os.path.join(data_root, 'train', 'low')))))
    print('测试集: {} 对'.format(len(os.listdir(os.path.join(data_root, 'test', 'low')))))
    print('')
    print('注意: 这是合成数据，仅用于代码验证。')
    print('正式实验请使用真实LOL数据集: https://daooshee.github.io/BMVC2018website/')
