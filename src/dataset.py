# 暗图像增强 - 数据集类定义

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class LowLightDataset(Dataset):
    # LOL低光照数据集
    def __init__(self, low_dir, high_dir, image_size=256, is_train=True):
        self.low_dir = low_dir
        self.high_dir = high_dir
        self.image_size = image_size
        self.is_train = is_train

        self.low_images = sorted(os.listdir(low_dir))
        self.high_images = sorted(os.listdir(high_dir))

        # 训练时使用数据增强
        if is_train:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
            ])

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

        # 转为tensor [0,1]
        low_tensor = self.transform(low_img)
        high_tensor = self.transform(high_img)

        return low_tensor, high_tensor, self.low_images[idx]

def create_dataloaders(data_root, batch_size=8, image_size=256, num_workers=2):
    # 创建训练和测试数据加载器
    train_dataset = LowLightDataset(
        low_dir=os.path.join(data_root, 'train', 'low'),
        high_dir=os.path.join(data_root, 'train', 'high'),
        image_size=image_size,
        is_train=True
    )

    test_dataset = LowLightDataset(
        low_dir=os.path.join(data_root, 'test', 'low'),
        high_dir=os.path.join(data_root, 'test', 'high'),
        image_size=image_size,
        is_train=False
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, test_loader
