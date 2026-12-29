# 暗图像增强 - 消融实验（彻底修复版）
# 5. PSNR用实际样本数而非batch_size
# 6. FLOPs统计完整增强流程

import os, sys, json, time, random, numpy as np, cv2, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import CBAM, MultiScaleDilatedConv, count_parameters
from dataset import _FilteredDataset
from metrics import calculate_psnr, calculate_ssim

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ssim_loss_fn(img1, img2, ws=11):
    C1, C2 = 0.01**2, 0.03**2
    k = torch.ones(3,1,ws,ws).to(img1.device)/(ws*ws)
    mu1 = nn.functional.conv2d(img1, k, groups=3, padding=ws//2)
    mu2 = nn.functional.conv2d(img2, k, groups=3, padding=ws//2)
    s1 = nn.functional.conv2d(img1*img1, k, groups=3, padding=ws//2) - mu1**2
    s2 = nn.functional.conv2d(img2*img2, k, groups=3, padding=ws//2) - mu2**2
    s12 = nn.functional.conv2d(img1*img2, k, groups=3, padding=ws//2) - mu1*mu2
    m = ((2*mu1*mu2+C1)*(2*s12+C2))/((mu1**2+mu2**2+C1)*(s1+s2+C2))
    return 1 - torch.mean(m)


# ---- 4个消融变体(与之前一致) ----
class AblationBase(nn.Module):
    def __init__(self, n=8):
        super().__init__(); self.n = n
        self.c1=nn.Conv2d(3,32,3,padding=1); self.c2=nn.Conv2d(32,32,3,padding=1)
        self.c3=nn.Conv2d(32,32,3,padding=1); self.c4=nn.Conv2d(32,32,3,padding=1)
        self.c5=nn.Conv2d(64,32,3,padding=1); self.c6=nn.Conv2d(64,32,3,padding=1)
        self.c7=nn.Conv2d(64,3*n,3,padding=1); self.relu=nn.ReLU(inplace=True)
    def forward(self,x):
        f1=self.relu(self.c1(x)); f2=self.relu(self.c2(f1))
        f3=self.relu(self.c3(f2)); f4=self.relu(self.c4(f3))
        f5=self.relu(self.c5(torch.cat([f3,f4],1)))
        f6=self.relu(self.c6(torch.cat([f2,f5],1)))
        return torch.tanh(self.c7(torch.cat([f1,f6],1)))
    def enhance(self,x,A=None):
        if A is None: A=self.forward(x)
        out=x
        for a in torch.split(A,3,dim=1): out=out+a*out*(1-out)
        return out

class AblationCBAM(AblationBase):
    def __init__(self,n=8): super().__init__(n); self.cbam=CBAM(32)
    def forward(self,x):
        f1=self.relu(self.c1(x)); f2=self.relu(self.c2(f1))
        f3=self.relu(self.c3(f2)); f4=self.relu(self.c4(f3)); f4=self.cbam(f4)
        f5=self.relu(self.c5(torch.cat([f3,f4],1)))
        f6=self.relu(self.c6(torch.cat([f2,f5],1)))
        return torch.tanh(self.c7(torch.cat([f1,f6],1)))

class AblationMSDC(AblationBase):
    def __init__(self,n=8): super().__init__(n); self.msdc=MultiScaleDilatedConv(32,32)
    def forward(self,x):
        f1=self.relu(self.c1(x)); f2=self.relu(self.c2(f1))
        f3=self.relu(self.c3(f2)); f4=self.relu(self.c4(f3)); f4=self.msdc(f4)
        f5=self.relu(self.c5(torch.cat([f3,f4],1)))
        f6=self.relu(self.c6(torch.cat([f2,f5],1)))
        return torch.tanh(self.c7(torch.cat([f1,f6],1)))

class AblationBoth(AblationBase):
    def __init__(self,n=8):
        super().__init__(n); self.cbam1=CBAM(32); self.cbam2=CBAM(32)
        self.msdc=MultiScaleDilatedConv(32,32)
    def forward(self,x):
        f1=self.relu(self.c1(x)); f2=self.relu(self.c2(f1))
        f3=self.relu(self.c3(f2)); f4=self.relu(self.c4(f3))
        f4=self.cbam1(f4); f4=self.msdc(f4)
        f5=self.relu(self.c5(torch.cat([f3,f4],1))); f5=self.cbam2(f5)
        f6=self.relu(self.c6(torch.cat([f2,f5],1)))
        return torch.tanh(self.c7(torch.cat([f1,f6],1)))


def estimate_flops_full(model, input_size=(1,3,256,256)):
    # 统计完整 forward + enhance 的总FLOPs
    # 逐元素运算: 每个元素2 FLOPs (1乘法+1加法)
    model.eval()
    total_flops = 0
    conv_flops = 0
    hooks = []
    def hook_fn(m, inp, out):
        nonlocal conv_flops
        if isinstance(m, nn.Conv2d):
            cin = m.in_channels // m.groups
            cout = m.out_channels
            k = m.kernel_size[0]
            hout, wout = out.shape[2], out.shape[3]
            conv_flops += 2 * cin * cout * k * k * hout * wout
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(hook_fn))
    dummy = torch.randn(input_size).to(next(model.parameters()).device)
    with torch.no_grad():
        _ = model.enhance(dummy)
    for h in hooks: h.remove()
    # 逐元素运算: enhance中每次迭代: out + alpha * out * (1 - out)
    # N次迭代 x (1次乘法 + 1次乘加 + 1次减法) x C x H x W
    B, C, H, W = input_size
    N = model.n
    elem_flops = N * 4 * C * H * W  # 4次逐元素运算 x C x H x W
    total_flops = conv_flops + elem_flops
    return total_flops / 1e6


def check_data(low_dir, high_dir):
    low_set = set(os.listdir(low_dir))
    high_set = set(os.listdir(high_dir))
    only_low = low_set - high_set
    only_high = high_set - low_set
    if only_low:
        raise FileNotFoundError('低光多余: {} ...'.format(list(only_low)[:3]))
    if only_high:
        raise FileNotFoundError('正常光多余: {} ...'.format(list(only_high)[:3]))
    return sorted(low_set & high_set)


def train_one(model, key, name, train_loader, val_loader, epochs, lr, seed, wd):
    set_seed(seed)
    model = model.to(device)
    l1 = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val_psnr = 0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for low, high, _ in train_loader:
            low, high = low.to(device), high.to(device)
            optimizer.zero_grad()
            A = model(low)
            enhanced = model.enhance(low, A)
            loss = l1(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)
            loss.backward(); optimizer.step()
            train_loss += loss.item()
        scheduler.step()
        model.eval()
        val_loss, val_psnr, val_count = 0, 0, 0
        with torch.no_grad():
            for low, high, _ in val_loader:
                low, high = low.to(device), high.to(device)
                A = model(low)
                enhanced = model.enhance(low, A)
                val_loss += (l1(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)).item()
                for i in range(enhanced.size(0)):
                    enh = enhanced[i].cpu().permute(1,2,0).numpy()
                    gt = high[i].cpu().permute(1,2,0).numpy()
                    eb = cv2.cvtColor(np.clip(enh*255,0,255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    gb = cv2.cvtColor(np.clip(gt*255,0,255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    val_psnr += calculate_psnr(eb, gb)
                    val_count += 1
        val_loss /= val_count  # 按实际图片数加权，不受batch_size影响
        val_psnr /= val_count  # 用实际样本数，不是batch_size
        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == epochs:
            print('  {} E{}/{}  val_psnr={:.2f}'.format(key, epoch, epochs, val_psnr))
    model.load_state_dict(best_state)
    return model


def evaluate_model(model, test_low_dir, test_high_dir):
    low_set = set(os.listdir(test_low_dir))
    high_set = set(os.listdir(test_high_dir))
    common = sorted(low_set & high_set)
    if len(common) == 0:
        raise FileNotFoundError('测试集无配对: {} <-> {}'.format(test_low_dir, test_high_dir))
    only_low = low_set - high_set
    only_high = high_set - low_set
    if only_low or only_high:
        raise FileNotFoundError(
            '测试集文件不匹配! low多余{}个 high多余{}个. 请确保两侧文件完全一致.'.format(
                len(only_low), len(only_high)))

    model.eval()
    psnr_list, ssim_list, times = [], [], []
    with torch.no_grad():
        for fname in common:
            img = cv2.imread(os.path.join(test_low_dir, fname))
            gt = cv2.imread(os.path.join(test_high_dir, fname))
            if img is None or gt is None:
                raise RuntimeError('无法读取: {}'.format(fname))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(img_rgb/255.0).float().permute(2,0,1).unsqueeze(0).to(device)
            if device == 'cuda': torch.cuda.synchronize()
            t0 = time.time()
            out = model.enhance(t)
            if device == 'cuda': torch.cuda.synchronize()
            times.append(time.time() - t0)
            out_bgr = cv2.cvtColor(
                np.clip(out.squeeze(0).permute(1,2,0).cpu().numpy()*255,0,255).astype(np.uint8),
                cv2.COLOR_RGB2BGR)
            psnr_list.append(calculate_psnr(out_bgr, gt))
            ssim_list.append(calculate_ssim(out_bgr, gt))

    if len(psnr_list) == 0:
        raise RuntimeError('评价失败: 0个有效样本')

    return {
        'psnr': float(np.mean(psnr_list)),
        'ssim': float(np.mean(ssim_list)),
        'time_ms': float(np.mean(times) * 1000),
        'flops': float(estimate_flops_full(model)),
        'params': count_parameters(model),
    }


def run_ablation(data_root='data/synthetic', epochs=20, batch_size=8, lr=1e-4, seed=42):
    if data_root is None:
        import os as _os
        if _os.path.exists('data/LOL/train/low') and len(_os.listdir('data/LOL/train/low')) > 0:
            data_root = 'data/LOL'
        elif _os.path.exists('data/synthetic/train/low') and len(_os.listdir('data/synthetic/train/low')) > 0:
            data_root = 'data/synthetic'
        else:
            print('无训练数据!'); import sys; sys.exit(1)
    print('数据: {}'.format(data_root))
    if not os.path.exists(os.path.join(data_root, 'train', 'low')):
        data_root = 'data/LOL'

    train_low = os.path.join(data_root, 'train', 'low')
    train_high = os.path.join(data_root, 'train', 'high')
    test_low = os.path.join(data_root, 'test', 'low')
    test_high = os.path.join(data_root, 'test', 'high')

    all_files = check_data(train_low, train_high)
    print('数据配对检查通过: {} 对'.format(len(all_files)))

    rng = random.Random(seed)
    rng.shuffle(all_files)
    val_count = max(1, int(len(all_files) * 0.15))
    train_ds = _FilteredDataset(train_low, train_high, set(all_files[val_count:]), 256, True)
    val_ds = _FilteredDataset(train_low, train_high, set(all_files[:val_count]), 256, False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    variants = [
        (AblationBase(), 'base', '基础Zero-DCE'),
        (AblationCBAM(), 'cbam', '+ CBAM注意力'),
        (AblationMSDC(), 'msdc', '+ 多尺度空洞卷积'),
        (AblationBoth(), 'both', '+ CBAM + 空洞卷积'),
    ]

    print('消融实验  epochs={} lr={} seed={}'.format(epochs, lr, seed))
    print('=' * 60)

    save_dir = os.path.join('models', 'ablation', 'seed_{}'.format(seed))
    os.makedirs(save_dir, exist_ok=True)

    all_results = []
    for model_cls, key, label in variants:
        print('--- {} ---'.format(label))
        model = train_one(model_cls, key, label, train_loader, val_loader, epochs, lr, seed, 1e-4)
        result = evaluate_model(model, test_low, test_high)
        result['name'] = label; result['key'] = key
        all_results.append(result)
        torch.save(model.state_dict(), os.path.join(save_dir, '{}.pth'.format(key)))

    print('')
    print('=' * 80)
    print('{:25s} {:>8s} {:>8s} {:>8s} {:>10s} {:>10s}'.format(
        '变体', 'PSNR', 'SSIM', '参数量', 'FLOPs(M)', '推理ms'))
    print('-' * 80)
    base_psnr = all_results[0]['psnr']
    for r in all_results:
        d = r['psnr'] - base_psnr
        print('{:25s} {:7.2f}{:+5.2f} {:7.4f} {:>6,}  {:>8.2f}  {:>8.2f}'.format(
            r['name'], r['psnr'], d, r['ssim'], r['params'], r['flops'], r['time_ms']))
    print('=' * 80)

    with open(os.path.join(save_dir, 'results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    print('结果: {}'.format(save_dir))
    return all_results


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', type=str, default=None)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    run_ablation(args.data_root, args.epochs, args.batch_size, args.lr, args.seed)
