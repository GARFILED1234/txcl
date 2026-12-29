# 暗图像增强 - 数据集类（最终版）
# 修复: 训练/验证独立实例 + 严格文件配对 + 宽高比保持

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import random


class LowLightDataset(Dataset):
    def __init__(self, low_dir, high_dir, image_size=256, is_train=True):
        self.low_dir = low_dir
        self.high_dir = high_dir
        self.image_size = image_size
        self.is_train = is_train

        # 严格配对：只保留两侧都存在的文件
        low_set = set(os.listdir(low_dir))
        high_set = set(os.listdir(high_dir))
        common = sorted(low_set & high_set)

        if len(common) == 0:
            raise ValueError(
                '低光和正常光目录中没有同名文件!\n'
                '  low: {} ({} 个文件)\n'.format(low_dir, len(low_set)) +
                '  high: {} ({} 个文件)\n'.format(high_dir, len(high_set)) +
                '请确保两侧文件名一致'
            )

        self.filenames = common
        if len(common) < len(low_set) or len(common) < len(high_set):
            missing_low = len(low_set) - len(common)
            missing_high = len(high_set) - len(common)
            print('警告: {} 个文件无法配对 (low缺{} high缺{})'.format(
                max(missing_low, missing_high), missing_low, missing_high))

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        low_img = cv2.imread(os.path.join(self.low_dir, fname))
        high_img = cv2.imread(os.path.join(self.high_dir, fname))

        if low_img is None or high_img is None:
            raise RuntimeError('无法读取图像: {}'.format(fname))

        low_img = cv2.cvtColor(low_img, cv2.COLOR_BGR2RGB)
        high_img = cv2.cvtColor(high_img, cv2.COLOR_BGR2RGB)

        # 保持宽高比缩放：先等比缩放到短边等于image_size，再中心裁剪
        low_img = self._resize_keep_ratio(low_img)
        high_img = self._resize_keep_ratio(high_img)

        # 训练时同步增强
        if self.is_train:
            low_img, high_img = self._sync_augment(low_img, high_img)

        # 转tensor [0,1]
        low_tensor = torch.from_numpy(low_img / 255.0).float().permute(2, 0, 1)
        high_tensor = torch.from_numpy(high_img / 255.0).float().permute(2, 0, 1)

        return low_tensor, high_tensor, fname

    def _resize_keep_ratio(self, img):
        h, w = img.shape[:2]
        size = self.image_size
        # 等比缩放：短边=size
        if h < w:
            new_h, new_w = size, int(w * size / h)
        else:
            new_h, new_w = int(h * size / w), size
        img = cv2.resize(img, (new_w, new_h))
        # 中心裁剪
        y = (new_h - size) // 2
        x = (new_w - size) // 2
        return img[y:y+size, x:x+size]

    def _sync_augment(self, low, high):
        # 同步水平翻转
        if random.random() > 0.5:
            low = np.fliplr(low).copy()
            high = np.fliplr(high).copy()
        # 同步90度旋转
        k = random.randint(0, 3)
        if k > 0:
            low = np.rot90(low, k).copy()
            high = np.rot90(high, k).copy()
        return low, high


def create_dataloaders(data_root, batch_size=8, image_size=256,
                       num_workers=0, val_ratio=0.15):
    # 创建独立的训练集和验证集（非共享Dataset）
    from torch.utils.data import DataLoader, Subset

    train_dir = os.path.join(data_root, 'train')
    test_dir = os.path.join(data_root, 'test')

    # 读取所有训练文件名，然后划分
    train_low = os.path.join(train_dir, 'low')
    train_high = os.path.join(train_dir, 'high')

    all_files = sorted(set(os.listdir(train_low)) & set(os.listdir(train_high)))
    if len(all_files) == 0:
        raise FileNotFoundError('训练目录中没有配对图像: {}'.format(train_dir))

    # 随机划分
    random.seed(42)
    random.shuffle(all_files)
    val_count = max(1, int(len(all_files) * val_ratio))
    val_files = set(all_files[:val_count])
    train_files = set(all_files[val_count:])

    # 分到两个独立目录的临时处理：使用Subset + 独立Dataset
    # 更干净的方案：创建时通过文件名过滤
    train_dataset = _FilteredDataset(
        train_low, train_high, train_files, image_size, is_train=True)
    val_dataset = _FilteredDataset(
        train_low, train_high, val_files, image_size, is_train=False)

    test_low = os.path.join(test_dir, 'low')
    test_high = os.path.join(test_dir, 'high')
    test_dataset = LowLightDataset(test_low, test_high, image_size, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1,
                             shuffle=False, num_workers=num_workers, pin_memory=True)

    print('训练集: {}  验证集: {}  测试集: {}'.format(
        len(train_dataset), len(val_dataset), len(test_dataset)))
    return train_loader, val_loader, test_loader


class _FilteredDataset(LowLightDataset):
    # 训练/验证独立实例，通过文件列表过滤
    def __init__(self, low_dir, high_dir, file_set, image_size, is_train):
        self.low_dir = low_dir
        self.high_dir = high_dir
        self.image_size = image_size
        self.is_train = is_train
        self.filenames = sorted(file_set)
