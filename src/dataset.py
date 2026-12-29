# 暗图像增强 - 数据集类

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

        low_set = set(os.listdir(low_dir))
        high_set = set(os.listdir(high_dir))
        common = sorted(low_set & high_set)

        if len(common) == 0:
            raise ValueError(
                '目录中没有同名文件: low={} high={}'.format(low_dir, high_dir))

        self.filenames = common

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]

        low_img = cv2.imread(os.path.join(self.low_dir, fname))
        high_img = cv2.imread(os.path.join(self.high_dir, fname))
        if low_img is None or high_img is None:
            raise RuntimeError('无法读取: {}'.format(fname))

        low_img = cv2.cvtColor(low_img, cv2.COLOR_BGR2RGB)
        high_img = cv2.cvtColor(high_img, cv2.COLOR_BGR2RGB)

        # 统一预处理：先统一resize到相同尺寸，再同步裁剪
        low_img, high_img = self._unified_preprocess(low_img, high_img)

        if self.is_train:
            low_img, high_img = self._sync_augment(low_img, high_img)

        low_tensor = torch.from_numpy(low_img / 255.0).float().permute(2, 0, 1)
        high_tensor = torch.from_numpy(high_img / 255.0).float().permute(2, 0, 1)

        return low_tensor, high_tensor, fname

    def _unified_preprocess(self, low, high):
        # 关键修复：统一预处理确保两图空间对齐
        # 1. 检查原图尺寸
        if low.shape[:2] != high.shape[:2]:
            # 尺寸不同：将high缩放到与low相同尺寸
            high = cv2.resize(high, (low.shape[1], low.shape[0]),
                              interpolation=cv2.INTER_LINEAR)

        h, w = low.shape[:2]
        size = self.image_size

        # 2. 同步等比缩放 + 同步裁剪
        if h == size and w == size:
            return low, high

        if self.is_train:
            # 训练：随机裁剪同一区域
            if min(h, w) >= size:
                y = random.randint(0, h - size)
                x = random.randint(0, w - size)
            else:
                # 先放大再随机裁剪
                scale = size / min(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                low = cv2.resize(low, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                high = cv2.resize(high, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                y = random.randint(0, new_h - size)
                x = random.randint(0, new_w - size)
        else:
            # 测试：中心裁剪
            if min(h, w) >= size:
                y = (h - size) // 2
                x = (w - size) // 2
            else:
                scale = size / min(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                low = cv2.resize(low, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                high = cv2.resize(high, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                y = (new_h - size) // 2
                x = (new_w - size) // 2

        low = low[y:y+size, x:x+size]
        high = high[y:y+size, x:x+size]

        return low, high

    def _sync_augment(self, low, high):
        if random.random() > 0.5:
            low = np.ascontiguousarray(np.fliplr(low))
            high = np.ascontiguousarray(np.fliplr(high))
        k = random.randint(0, 3)
        if k > 0:
            low = np.ascontiguousarray(np.rot90(low, k))
            high = np.ascontiguousarray(np.rot90(high, k))
        return low, high


class _FilteredDataset(LowLightDataset):

    def __init__(self, low_dir, high_dir, file_set, image_size, is_train):
        self.low_dir = low_dir
        self.high_dir = high_dir
        self.image_size = image_size
        self.is_train = is_train
        self.filenames = sorted(file_set)


def create_dataloaders(data_root, batch_size=8, image_size=256,
                       num_workers=0, val_ratio=0.15):
    from torch.utils.data import DataLoader

    train_dir = os.path.join(data_root, 'train')
    test_dir = os.path.join(data_root, 'test')
    train_low = os.path.join(train_dir, 'low')
    train_high = os.path.join(train_dir, 'high')

    all_files = sorted(set(os.listdir(train_low)) & set(os.listdir(train_high)))
    if len(all_files) == 0:
        raise FileNotFoundError('训练目录无配对图像: {}'.format(train_dir))

    rng = random.Random(42)
    rng.shuffle(all_files)
    val_count = max(1, int(len(all_files) * val_ratio))
    val_files = set(all_files[:val_count])
    train_files = set(all_files[val_count:])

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
