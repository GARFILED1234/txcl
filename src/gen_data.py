import os, cv2, numpy as np

def create_random_image(size=256):
    img = np.zeros((size, size, 3), dtype=np.float32)
    x = np.linspace(0, 4*np.pi, size)
    y = np.linspace(0, 4*np.pi, size)
    X, Y = np.meshgrid(x, y)
    for c in range(3):
        phase = np.random.rand() * 2 * np.pi
        freq = 1 + np.random.rand() * 2
        img[:,:,c] = 0.5 + 0.3 * np.sin(freq * X + phase) * np.cos(freq * Y + phase)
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

for split, n in [('train', 200), ('test', 20)]:
    for sub in ['low', 'high']:
        os.makedirs(os.path.join('data', 'LOL', split, sub), exist_ok=True)
    for i in range(n):
        high = create_random_image(256)
        low = simulate_low_light(high)
        cv2.imwrite(os.path.join('data', 'LOL', split, 'high', f'{i:04d}.png'), high)
        cv2.imwrite(os.path.join('data', 'LOL', split, 'low', f'{i:04d}.png'), low)

print('合成数据集创建完成')
print('训练集:', len(os.listdir('data/LOL/train/low')), '对')
print('测试集:', len(os.listdir('data/LOL/test/low')), '对')
