# 暗图像增强 - 消融实验（修复版）
# 分别训练并对比各模块贡献

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import CBAM, MultiScaleDilatedConv, count_parameters
from dataset import LowLightDataset

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def ssim_loss_fn(img1, img2, ws=11):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    k = torch.ones(3, 1, ws, ws).to(img1.device) / (ws ** 2)
    mu1 = nn.functional.conv2d(img1, k, groups=3, padding=ws // 2)
    mu2 = nn.functional.conv2d(img2, k, groups=3, padding=ws // 2)
    s1 = nn.functional.conv2d(img1 * img1, k, groups=3, padding=ws // 2) - mu1 ** 2
    s2 = nn.functional.conv2d(img2 * img2, k, groups=3, padding=ws // 2) - mu2 ** 2
    s12 = nn.functional.conv2d(img1 * img2, k, groups=3, padding=ws // 2) - mu1 * mu2
    m = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))
    return 1 - torch.mean(m)


# 消融实验的4个变体
class AblationBase(nn.Module):
    # 基础Zero-DCE（无任何改进）
    def __init__(self, n=8):
        super().__init__()
        self.n = n
        self.c1 = nn.Conv2d(3, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 32, 3, padding=1)
        self.c4 = nn.Conv2d(32, 32, 3, padding=1)
        self.c5 = nn.Conv2d(64, 32, 3, padding=1)
        self.c6 = nn.Conv2d(64, 32, 3, padding=1)
        self.c7 = nn.Conv2d(64, 3 * n, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        f1 = self.relu(self.c1(x))
        f2 = self.relu(self.c2(f1))
        f3 = self.relu(self.c3(f2))
        f4 = self.relu(self.c4(f3))
        f5 = self.relu(self.c5(torch.cat([f3, f4], 1)))
        f6 = self.relu(self.c6(torch.cat([f2, f5], 1)))
        return torch.tanh(self.c7(torch.cat([f1, f6], 1)))

    def enhance(self, x, A=None):
        if A is None:
            A = self.forward(x)
        out = x
        for a in torch.split(A, 3, dim=1):
            out = out + a * out * (1 - out)
        return out


class AblationCBAM(AblationBase):
    # 仅加CBAM
    def __init__(self, n=8):
        super().__init__(n)
        self.cbam = CBAM(32)

    def forward(self, x):
        f1 = self.relu(self.c1(x))
        f2 = self.relu(self.c2(f1))
        f3 = self.relu(self.c3(f2))
        f4 = self.relu(self.c4(f3))
        f4 = self.cbam(f4)
        f5 = self.relu(self.c5(torch.cat([f3, f4], 1)))
        f6 = self.relu(self.c6(torch.cat([f2, f5], 1)))
        return torch.tanh(self.c7(torch.cat([f1, f6], 1)))


class AblationMSDC(AblationBase):
    # 仅加多尺度空洞卷积
    def __init__(self, n=8):
        super().__init__(n)
        self.msdc = MultiScaleDilatedConv(32, 32)

    def forward(self, x):
        f1 = self.relu(self.c1(x))
        f2 = self.relu(self.c2(f1))
        f3 = self.relu(self.c3(f2))
        f4 = self.relu(self.c4(f3))
        f4 = self.msdc(f4)
        f5 = self.relu(self.c5(torch.cat([f3, f4], 1)))
        f6 = self.relu(self.c6(torch.cat([f2, f5], 1)))
        return torch.tanh(self.c7(torch.cat([f1, f6], 1)))


class AblationBoth(AblationBase):
    # CBAM + MSDC
    def __init__(self, n=8):
        super().__init__(n)
        self.cbam = CBAM(32)
        self.msdc = MultiScaleDilatedConv(32, 32)

    def forward(self, x):
        f1 = self.relu(self.c1(x))
        f2 = self.relu(self.c2(f1))
        f3 = self.relu(self.c3(f2))
        f4 = self.relu(self.c4(f3))
        f4 = self.cbam(f4)
        f4 = self.msdc(f4)
        f5 = self.relu(self.c5(torch.cat([f3, f4], 1)))
        f6 = self.relu(self.c6(torch.cat([f2, f5], 1)))
        return torch.tanh(self.c7(torch.cat([f1, f6], 1)))


def train_one_ablation(model, name, train_loader, val_loader, epochs=20, lr=1e-4):
    print('')
    print('训练: {} (参数量: {:,})'.format(name, count_parameters(model)))

    l1 = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val = float('inf')
    os.makedirs('models', exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for low, high, _ in train_loader:
            low, high = low.to(device), high.to(device)
            optimizer.zero_grad()
            A = model(low)
            enhanced = model.enhance(low, A)
            loss = l1(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for low, high, _ in val_loader:
                low, high = low.to(device), high.to(device)
                A = model(low)
                enhanced = model.enhance(low, A)
                val_loss += (l1(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)).item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), 'models/ablation_{}.pth'.format(name))

        if epoch % 10 == 0:
            print('  {} Epoch {}/{}  train={:.4f}  val={:.4f}'.format(
                name, epoch, epochs, train_loss, val_loss))

    print('  {} 完成, best_val={:.4f}'.format(name, best_val))
    return best_val


def run_ablation(data_root='data/synthetic', epochs=20, batch_size=8):
    # 兼容旧路径
    train_low = os.path.join(data_root, 'train', 'low')
    if not os.path.exists(train_low):
        data_root = 'data/LOL'

    full_dataset = LowLightDataset(
        low_dir=os.path.join(data_root, 'train', 'low'),
        high_dir=os.path.join(data_root, 'train', 'high'),
        image_size=256, is_train=True
    )

    val_size = int(len(full_dataset) * 0.15)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    variants = [
        (AblationBase(), 'base'),
        (AblationCBAM(), 'cbam'),
        (AblationMSDC(), 'msdc'),
        (AblationBoth(), 'both'),
    ]

    results = {}
    for model, name in variants:
        model = model.to(device)
        val_loss = train_one_ablation(model, name, train_loader, val_loader, epochs)
        results[name] = {
            'params': count_parameters(model),
            'val_loss': val_loss,
        }

    print('')
    print('=' * 60)
    print('消融实验结果 (统一使用L1+SSIM损失, {} epoch)'.format(epochs))
    print('-' * 60)
    print('{:20s} {:>10s} {:>12s}'.format('变体', '参数量', '验证Loss'))
    print('-' * 60)
    base_loss = results['base']['val_loss']
    for name, info in results.items():
        delta = ''
        if name != 'base':
            d = base_loss - info['val_loss']
            delta = ' ({:+.4f})'.format(d)
        print('{:20s} {:>8,}  {:>8.4f}{}'.format(
            name, info['params'], info['val_loss'], delta))
    print('=' * 60)
    print('base=基础Zero-DCE, cbam=+注意力, msdc=+空洞卷积, both=+两者')
    print('loss越低越好，delta为相对于base的提升量')

    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='data/synthetic')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()
    run_ablation(args.data_root, args.epochs, args.batch_size)
