# 暗图像增强 - 消融实验（最终版）
# 修复: Both=正式ImprovedZeroDCE + 独立验证集 + 完整测试指标 + 保存历史

import os
import sys
import time
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import CBAM, MultiScaleDilatedConv, count_parameters
from dataset import LowLightDataset
from metrics import calculate_psnr, calculate_ssim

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


# ---- 4个消融变体，Both严格等于ImprovedZeroDCE ----
class AblationBase(nn.Module):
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
    # 与正式ImprovedZeroDCE一致: f4位置加CBAM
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
    # f4位置加MSDC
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
    # 严格等于ImprovedZeroDCE: f4+f5位置两次CBAM + f4位置MSDC
    def __init__(self, n=8):
        super().__init__(n)
        self.cbam1 = CBAM(32)
        self.cbam2 = CBAM(32)
        self.msdc = MultiScaleDilatedConv(32, 32)

    def forward(self, x):
        f1 = self.relu(self.c1(x))
        f2 = self.relu(self.c2(f1))
        f3 = self.relu(self.c3(f2))
        f4 = self.relu(self.c4(f3))
        f4 = self.cbam1(f4)
        f4 = self.msdc(f4)
        f5 = self.relu(self.c5(torch.cat([f3, f4], 1)))
        f5 = self.cbam2(f5)
        f6 = self.relu(self.c6(torch.cat([f2, f5], 1)))
        return torch.tanh(self.c7(torch.cat([f1, f6], 1)))


# ---- 训练一个消融变体 ----
def train_one_ablation(model, name, train_loader, val_loader, epochs=20, lr=1e-4):
    print('训练: {} (参数量: {:,})'.format(name, count_parameters(model)))
    model = model.to(device)
    l1 = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val = float('inf')
    best_state = None
    history = {'epoch': [], 'train_loss': [], 'val_loss': []}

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
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == epochs:
            print('  Epoch {}/{}  train={:.4f}  val={:.4f}'.format(
                epoch, epochs, train_loss, val_loss))

    # 保存最佳模型
    os.makedirs('models', exist_ok=True)
    torch.save(best_state, 'models/ablation_{}.pth'.format(name))
    with open('models/ablation_{}_history.json'.format(name), 'w') as f:
        json.dump(history, f)

    print('  {} 完成, best_val={:.4f}'.format(name, best_val))
    return best_val, best_state


# ---- 评估一个消融模型在测试集上的表现 ----
def evaluate_ablation(model, name, test_low_dir, test_high_dir):
    model = model.to(device)
    model.eval()

    psnr_list, ssim_list, times = [], [], []
    with torch.no_grad():
        for fname in os.listdir(test_low_dir):
            img = cv2.imread(os.path.join(test_low_dir, fname))
            gt_path = os.path.join(test_high_dir, fname)
            if img is None or not os.path.exists(gt_path):
                continue
            gt = cv2.imread(gt_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(img_rgb / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(device)

            if device == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()
            out = model.enhance(t)
            if device == 'cuda':
                torch.cuda.synchronize()
            times.append(time.time() - t0)

            out = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
            out = np.clip(out * 255, 0, 255).astype(np.uint8)
            out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

            psnr_list.append(calculate_psnr(out_bgr, gt))
            ssim_list.append(calculate_ssim(out_bgr, gt))

    return {
        'name': name,
        'params': count_parameters(model),
        'psnr': np.mean(psnr_list),
        'ssim': np.mean(ssim_list),
        'time_ms': np.mean(times) * 1000,
    }


# ---- 主函数 ----
def run_ablation(data_root='data/synthetic', epochs=20, batch_size=8):
    # 兼容旧路径
    if not os.path.exists(os.path.join(data_root, 'train', 'low')):
        data_root = 'data/LOL'

    train_low = os.path.join(data_root, 'train', 'low')
    train_high = os.path.join(data_root, 'train', 'high')
    test_low = os.path.join(data_root, 'test', 'low')
    test_high = os.path.join(data_root, 'test', 'high')

    # 创建独立的训练/验证集
    all_files = sorted(set(os.listdir(train_low)) & set(os.listdir(train_high)))
    import random as _random
    _random.seed(42)
    _random.shuffle(all_files)
    val_count = max(1, int(len(all_files) * 0.15))
    val_files = set(all_files[:val_count])
    train_files = set(all_files[val_count:])

    from dataset import _FilteredDataset
    train_ds = _FilteredDataset(train_low, train_high, train_files, 256, is_train=True)
    val_ds = _FilteredDataset(train_low, train_high, val_files, 256, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    variants = [
        (AblationBase(), 'base', '基础Zero-DCE'),
        (AblationCBAM(), 'cbam', '+ CBAM注意力'),
        (AblationMSDC(), 'msdc', '+ 多尺度空洞卷积'),
        (AblationBoth(), 'both', '+ CBAM + 空洞卷积 (改进版)'),
    ]

    print('=' * 60)
    print('消融实验 ({} epoch, L1+SSIM损失)'.format(epochs))
    print('训练集: {}  验证集: {}'.format(len(train_ds), len(val_ds)))
    print('=' * 60)

    all_results = []
    for model_cls, key, label in variants:
        val_loss, best_state = train_one_ablation(
            model_cls, key, train_loader, val_loader, epochs)
        # 加载最佳权重评估测试集
        model_cls.load_state_dict(best_state)
        result = evaluate_ablation(model_cls, label, test_low, test_high)
        result['val_loss'] = val_loss
        all_results.append(result)

    # 输出完整对比表
    print('')
    print('=' * 70)
    print('消融实验结果汇总')
    print('-' * 70)
    print('{:25s} {:>8s} {:>8s} {:>8s} {:>10s} {:>10s}'.format(
        '变体', 'PSNR', 'SSIM', '参数量', '推理时间ms', '验证Loss'))
    print('-' * 70)
    base_psnr = all_results[0]['psnr']
    base_ssim = all_results[0]['ssim']
    for r in all_results:
        d_psnr = r['psnr'] - base_psnr
        d_ssim = r['ssim'] - base_ssim
        print('{:25s} {:7.2f}{:+5.2f} {:7.4f}{:+5.4f} {:>6,}  {:>8.2f}  {:>8.4f}'.format(
            r['name'], r['psnr'], d_psnr, r['ssim'], d_ssim,
            r['params'], r['time_ms'], r['val_loss']))
    print('=' * 70)

    # 保存结果
    with open('models/ablation_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print('结果已保存: models/ablation_results.json')

    return all_results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='data/synthetic')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()
    run_ablation(args.data_root, args.epochs, args.batch_size)
