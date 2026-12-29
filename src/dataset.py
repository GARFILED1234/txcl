# 暗图像增强 - 数据集类

import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from common import check_data_pairing


class LowLightDataset(Dataset):
    def __init__(self, low_dir, high_dir, image_size=256, is_train=True, seed=42):
        self.low_dir = low_dir
        self.high_dir = high_dir
        if image_size is not None and (not isinstance(image_size, int) or image_size < 11):
            raise ValueError("image_size 必须是 None 或 >= 11 的整数")
        self.image_size = image_size
        self.is_train = is_train
        self.seed = int(seed)
        self.epoch = 0
        self.filenames = check_data_pairing(low_dir, high_dir, min_pairs=1)

    def __len__(self):
        return len(self.filenames)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        low_img = cv2.imread(os.path.join(self.low_dir, fname))
        high_img = cv2.imread(os.path.join(self.high_dir, fname))
        if low_img is None or high_img is None:
            raise RuntimeError("无法读取配对图像: {}".format(fname))
        low_img = cv2.cvtColor(low_img, cv2.COLOR_BGR2RGB)
        high_img = cv2.cvtColor(high_img, cv2.COLOR_BGR2RGB)
        rng = random.Random(self.seed + self.epoch * 1000003 + idx * 9176)
        low_img, high_img = self._unified_preprocess(low_img, high_img, fname, rng)
        if self.is_train:
            low_img, high_img = self._sync_augment(low_img, high_img, rng)
        low_tensor = torch.from_numpy(low_img / 255.0).float().permute(2, 0, 1)
        high_tensor = torch.from_numpy(high_img / 255.0).float().permute(2, 0, 1)
        return low_tensor, high_tensor, fname

    def _unified_preprocess(self, low, high, fname="", rng=None):
        if low.shape[:2] != high.shape[:2]:
            raise ValueError(
                "配对图像尺寸不一致: {} low={} high={}；请先核实配对关系，勿自动拉伸GT".format(
                    os.path.basename(fname), low.shape[:2], high.shape[:2]))
        h, w = low.shape[:2]
        size = self.image_size
        if size is None:
            return low, high
        if h == size and w == size:
            return low, high
        if min(h, w) < size:
            scale = size / min(h, w)
            new_h = max(size, int(round(h * scale)))
            new_w = max(size, int(round(w * scale)))
            low = cv2.resize(low, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            high = cv2.resize(high, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            h, w = new_h, new_w
        rng = rng or random.Random(0)
        if self.is_train:
            y = rng.randint(0, h - size)
            x = rng.randint(0, w - size)
        else:
            y = (h - size) // 2
            x = (w - size) // 2
        return low[y:y + size, x:x + size], high[y:y + size, x:x + size]

    def _sync_augment(self, low, high, rng=None):
        rng = rng or random.Random(0)
        if rng.random() > 0.5:
            low = np.ascontiguousarray(np.fliplr(low))
            high = np.ascontiguousarray(np.fliplr(high))
        k = rng.randint(0, 3)
        if k > 0:
            low = np.ascontiguousarray(np.rot90(low, k))
            high = np.ascontiguousarray(np.rot90(high, k))
        return low, high


class _FilteredDataset(LowLightDataset):
    def __init__(self, low_dir, high_dir, file_set, image_size, is_train, seed=42):
        self.low_dir = low_dir
        self.high_dir = high_dir
        if image_size is not None and (not isinstance(image_size, int) or image_size < 11):
            raise ValueError("image_size 必须是 None 或 >= 11 的整数")
        self.image_size = image_size
        self.is_train = is_train
        self.seed = int(seed)
        self.epoch = 0
        self.filenames = sorted(file_set)
        if not self.filenames:
            raise ValueError("数据集为空: {}".format(low_dir))


def create_dataloaders(data_root, batch_size=8, image_size=256,
                       num_workers=0, val_ratio=0.15, seed=42):
    train_low = os.path.join(data_root, "train", "low")
    train_high = os.path.join(data_root, "train", "high")
    test_low = os.path.join(data_root, "test", "low")
    test_high = os.path.join(data_root, "test", "high")
    all_files = check_data_pairing(train_low, train_high, min_pairs=2)
    check_data_pairing(test_low, test_high, min_pairs=1)
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio 必须在0和1之间")
    rng = random.Random(seed)
    rng.shuffle(all_files)
    val_count = max(1, int(len(all_files) * val_ratio))
    if val_count >= len(all_files):
        raise ValueError("训练数据不足，无法同时划分训练集和验证集")
    train_files = set(all_files[val_count:])
    val_files = set(all_files[:val_count])
    train_dataset = _FilteredDataset(train_low, train_high, train_files, image_size, True, seed)
    val_dataset = _FilteredDataset(train_low, train_high, val_files, None, False, seed)
    test_dataset = LowLightDataset(test_low, test_high, None, False)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                              generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False,
                             num_workers=num_workers, pin_memory=torch.cuda.is_available())
    print("训练集: {}  验证集: {}  测试集: {}".format(
        len(train_dataset), len(val_dataset), len(test_dataset)))
    return train_loader, val_loader, test_loader
