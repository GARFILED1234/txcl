# 暗图像增强 - 数据集类（修复版）
# 修复: 数据增强同步 + 训练验证集划分

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import random


class LowLightDataset(Dataset):
    # LOL低光照数据集
    def __init__(self, low_dir, high_dir, image_size=256, is_train=True):
        self.low_dir = low_dir
        self.high_dir = high_dir
        self.image_size = image_size
        self.is_train = is_train

        self.low_images = sorted(os.listdir(low_dir))
        self.high_images = sorted(os.listdir(high_dir))

        # 转为tensor的固定变换
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.low_images)

    def __getitem__(self, idx):
        low_path = os.path.join(self.low_dir, self.low_images[idx])
        high_path = os.path.join(self.high_dir, self.high_images[idx])

        # 读取BGR转RGB
        low_img = cv2.imread(low_path)
        high_img = cv2.imread(high_path)
        low_img = cv2.cvtColor(low_img, cv2.COLOR_BGR2RGB)
        high_img = cv2.cvtColor(high_img, cv2.COLOR_BGR2RGB)

        # 缩放到统一大小
        low_img = cv2.resize(low_img, (self.image_size, self.image_size))
        high_img = cv2.resize(high_img, (self.image_size, self.image_size))

        # 训练时使用同步数据增强
        if self.is_train:
            # 同步随机水平翻转
            if random.random() > 0.5:
                low_img = np.fliplr(low_img).copy()
                high_img = np.fliplr(high_img).copy()

            # 同步随机90度旋转
            k = random.randint(0, 3)
            if k > 0:
                low_img = np.rot90(low_img, k).copy()
                high_img = np.rot90(high_img, k).copy()

        # 转为tensor [0,1]
        low_tensor = self.to_tensor(low_img)
        high_tensor = self.to_tensor(high_img)

        return low_tensor, high_tensor, self.low_images[idx]


def create_dataloaders(data_root, batch_size=8, image_size=256,
                       num_workers=0, val_ratio=0.15):
    # 创建训练、验证和测试数据加载器
    # val_ratio: 从训练集中划分的验证集比例

    from torch.utils.data import DataLoader, random_split

    full_train_dataset = LowLightDataset(
        low_dir=os.path.join(data_root, 'train', 'low'),
        high_dir=os.path.join(data_root, 'train', 'high'),
        image_size=image_size, is_train=True
    )

    # 划分训练集和验证集
    val_size = int(len(full_train_dataset) * val_ratio)
    train_size = len(full_train_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # 验证集不需要增强
    val_dataset.dataset.is_train = False

    test_dataset = LowLightDataset(
        low_dir=os.path.join(data_root, 'test', 'low'),
        high_dir=os.path.join(data_root, 'test', 'high'),
        image_size=image_size, is_train=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader
