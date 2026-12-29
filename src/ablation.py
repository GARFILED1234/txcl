# 暗图像增强 - 消融实验 (最终版)

import os, sys, json, time, random, numpy as np, cv2
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import CBAM, MultiScaleDilatedConv, count_parameters
from dataset import _FilteredDataset
from metrics import calculate_psnr, calculate_ssim
from common import list_image_files, resolve_data_root, check_data_pairing
from experiment_utils import hash_pairs

device = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ssim_loss_fn(img1, img2, ws=11):
    C1, C2 = 0.01**2, 0.03**2
    k = torch.ones(3,1,ws,ws).to(img1.device)/(ws*ws)
    mu1 = nn.functional.conv2d(img1,k,groups=3,padding=ws//2)
    mu2 = nn.functional.conv2d(img2,k,groups=3,padding=ws//2)
    s1 = nn.functional.conv2d(img1*img1,k,groups=3,padding=ws//2)-mu1**2
    s2 = nn.functional.conv2d(img2*img2,k,groups=3,padding=ws//2)-mu2**2
    s12 = nn.functional.conv2d(img1*img2,k,groups=3,padding=ws//2)-mu1*mu2
    m = ((2*mu1*mu2+C1)*(2*s12+C2))/((mu1**2+mu2**2+C1)*(s1+s2+C2))
    return 1-torch.mean(m)


# ---- 4个消融变体 ----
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
    def __init__(self, n=8):
        super().__init__(n)
        # 与 ImprovedZeroDCE 保持相同的两个注意力插入位置
        self.cbam1 = CBAM(32)
        self.cbam2 = CBAM(32)

    def forward(self, x):
        f1 = self.relu(self.c1(x))
        f2 = self.relu(self.c2(f1))
        f3 = self.relu(self.c3(f2))
        f4 = self.relu(self.c4(f3))
        f4 = self.cbam1(f4)
        f5 = self.relu(self.c5(torch.cat([f3, f4], 1)))
        f5 = self.cbam2(f5)
        f6 = self.relu(self.c6(torch.cat([f2, f5], 1)))
        return torch.tanh(self.c7(torch.cat([f1, f6], 1)))


class AblationMSDC(AblationBase):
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


def estimate_flops_full(model, input_size=(1, 3, 256, 256)):
    # 仅估算卷积和曲线增强主要运算；不是完整逐算子 FLOPs profiler
    model.eval()
    conv_flops = 0
    hooks = []

    def hook_fn(module, inputs, output):
        nonlocal conv_flops
        if isinstance(module, nn.Conv2d):
            cin = module.in_channels // module.groups
            cout = module.out_channels
            kernel_h, kernel_w = module.kernel_size
            out_h, out_w = output.shape[2], output.shape[3]
            batch = output.shape[0]
            conv_flops += 2 * batch * cin * cout * kernel_h * kernel_w * out_h * out_w

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(hook_fn))
    dummy = torch.randn(input_size).to(next(model.parameters()).device)
    with torch.no_grad():
        output = model.enhance(dummy)
    for hook in hooks:
        hook.remove()

    batch, channels, height, width = output.shape
    iterations = getattr(model, "n", getattr(model, "curve_iterations", None))
    if iterations is None:
        raise AttributeError("模型缺少曲线迭代次数属性")
    # 曲线增强: out + a * out * (1 - out)，每次约4次逐元素运算
    curve_flops = iterations * 4 * batch * channels * height * width
    # 未完整计入池化、注意力、拼接、激活等算子；该值仅为卷积+曲线运算下界估算
    return (conv_flops + curve_flops) / 1e6


def train_one(model_cls, key, name, train_loader, val_loader, epochs, lr, seed, wd):
    set_seed(seed)
    # 每个变体重置 DataLoader 随机数生成器，保证训练样本顺序可比
    if getattr(train_loader, "generator", None) is not None:
        train_loader.generator.manual_seed(seed + 1)
    model = model_cls().to(device)
    l1 = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val_psnr = float("-inf")
    best_state = None
    for epoch in range(1, epochs+1):
        train_loader.dataset.set_epoch(epoch)
        model.train()
        train_loss, train_samples = 0.0, 0
        for low, high, _ in train_loader:
            low, high = low.to(device), high.to(device)
            optimizer.zero_grad()
            A = model(low)
            enhanced = model.enhance(low, A)
            loss = l1(enhanced, high) + 0.5*ssim_loss_fn(enhanced, high)
            loss.backward(); optimizer.step()
            train_loss += loss.item() * low.size(0)
            train_samples += low.size(0)
        scheduler.step()
        model.eval()
        val_loss, val_psnr, val_count = 0.0, 0.0, 0
        with torch.no_grad():
            for low, high, _ in val_loader:
                low, high = low.to(device), high.to(device)
                A = model(low)
                enhanced = model.enhance(low, A)
                for i in range(enhanced.size(0)):
                    sample_loss = l1(enhanced[i:i+1], high[i:i+1]) + 0.5 * ssim_loss_fn(enhanced[i:i+1], high[i:i+1])
                    val_loss += sample_loss.item()
                for i in range(enhanced.size(0)):
                    eb = cv2.cvtColor(
                        np.clip(enhanced[i].cpu().permute(1,2,0).numpy()*255,0,255).astype(np.uint8),
                        cv2.COLOR_RGB2BGR)
                    gb = cv2.cvtColor(
                        np.clip(high[i].cpu().permute(1,2,0).numpy()*255,0,255).astype(np.uint8),
                        cv2.COLOR_RGB2BGR)
                    val_psnr += calculate_psnr(eb, gb)
                    val_count += 1
        if val_count == 0: raise RuntimeError("验证集为空")
        train_loss /= max(train_samples, 1)
        val_loss /= val_count
        val_psnr /= val_count
        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == epochs:
            print("  {} E{}/{}  val_psnr={:.2f}".format(key, epoch, epochs, val_psnr))
    if best_state is None:
        raise RuntimeError("{} 未获得有效的最佳模型权重".format(key))
    model.load_state_dict(best_state)
    return model


def evaluate_model(model, test_low_dir, test_high_dir):
    low_set = set(list_image_files(test_low_dir))
    high_set = set(list_image_files(test_high_dir))
    common = sorted(low_set & high_set)
    only_low = low_set - high_set
    only_high = high_set - low_set
    if only_low or only_high:
        raise FileNotFoundError(
            "测试集文件不匹配! low多余{} high多余{}".format(len(only_low), len(only_high)))
    if len(common) == 0:
        raise FileNotFoundError("测试集无配对")

    model.eval()
    psnr_list, ssim_list, times = [], [], []
    warmup_img = cv2.imread(os.path.join(test_low_dir, common[0]))
    if warmup_img is None:
        raise RuntimeError("无法读取预热图片: {}".format(common[0]))
    warmup_rgb = cv2.cvtColor(warmup_img, cv2.COLOR_BGR2RGB)
    warmup_tensor = torch.from_numpy(warmup_rgb / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(3):
            _ = model.enhance(warmup_tensor)
    if device == "cuda":
        torch.cuda.synchronize()
    with torch.no_grad():
        for fname in common:
            img = cv2.imread(os.path.join(test_low_dir, fname))
            gt = cv2.imread(os.path.join(test_high_dir, fname))
            if img is None or gt is None:
                raise RuntimeError("无法读取: {}".format(fname))
            if img.shape != gt.shape:
                raise ValueError("测试图像尺寸不一致: {}".format(fname))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(img_rgb/255.0).float().permute(2,0,1).unsqueeze(0).to(device)
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.enhance(t)
            if device == "cuda": torch.cuda.synchronize()
            times.append(time.perf_counter()-t0)
            out_bgr = cv2.cvtColor(
                np.clip(out.squeeze(0).permute(1,2,0).cpu().numpy()*255,0,255).astype(np.uint8),
                cv2.COLOR_RGB2BGR)
            psnr_list.append(calculate_psnr(out_bgr, gt))
            ssim_list.append(calculate_ssim(out_bgr, gt))

    if len(psnr_list) == 0:
        raise RuntimeError("评价样本数为0")

    # 按每张测试图像的真实尺寸估算 FLOPs，再按图片数加权平均
    shape_counts = {}
    for fname in common:
        image = cv2.imread(os.path.join(test_low_dir, fname))
        if image is None:
            raise RuntimeError("无法读取测试图片: {}".format(fname))
        shape = tuple(image.shape[:2])
        shape_counts[shape] = shape_counts.get(shape, 0) + 1
    flops_by_shape = {shape: estimate_flops_full(model, (1, 3, shape[0], shape[1]))
                      for shape in shape_counts}
    flops = sum(flops_by_shape[s] * n for s, n in shape_counts.items()) / len(common)

    return {
        "psnr": float(np.mean(psnr_list)),
        "ssim": float(np.mean(ssim_list)),
        "time_ms": float(np.mean(times)*1000),
        "flops_estimated": float(flops),
        "flops_input_sizes": [{"height": s[0], "width": s[1], "count": n}
                              for s, n in sorted(shape_counts.items())],
        "params": count_parameters(model),
    }


def run_ablation(data_root=None, epochs=20, batch_size=8, lr=1e-4, seed=42, image_size=256):
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs、batch_size必须为正整数，lr必须大于0")
    data_root = resolve_data_root(data_root, "train")
    print("数据: {}".format(data_root))
    if data_root == "data/synthetic":
        print("注意: 合成数据仅用于代码验证")

    train_low = os.path.join(data_root, "train", "low")
    train_high = os.path.join(data_root, "train", "high")
    test_low = os.path.join(data_root, "test", "low")
    test_high = os.path.join(data_root, "test", "high")

    all_files = check_data_pairing(train_low, train_high, min_pairs=2)
    if len(all_files) < 2:
        raise ValueError("训练数据不足: 至少2对")
    test_files = check_data_pairing(test_low, test_high, min_pairs=1)  # 测试集也严格检查

    rng = random.Random(seed)
    all_files = list(all_files)
    rng.shuffle(all_files)
    val_count = max(1, int(len(all_files)*0.15))
    # 样本级确定性增强：相同 seed/epoch/index 让所有变体获得完全相同的输入变换
    train_ds = _FilteredDataset(train_low, train_high, set(all_files[val_count:]), image_size, True, seed)
    # 验证集使用原始分辨率，和测试集评价保持一致
    val_ds = _FilteredDataset(train_low, train_high, set(all_files[:val_count]), None, False, seed)
    train_generator = torch.Generator()
    train_generator.manual_seed(seed + 1)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              generator=train_generator)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    variants = [
        (AblationBase, "base", "基础Zero-DCE"),
        (AblationCBAM, "cbam", "+ CBAM注意力"),
        (AblationMSDC, "msdc", "+ 多尺度空洞卷积"),
        (AblationBoth, "both", "+ CBAM + 空洞卷积"),
    ]

    print("消融实验  epochs={} lr={} seed={}".format(epochs, lr, seed))
    print("训练: {}  验证: {}".format(len(train_ds), len(val_ds)))
    print("=" * 60)

    save_dir = os.path.join("models", "ablation", "seed_{}".format(seed))
    os.makedirs(save_dir, exist_ok=True)

    all_results = []
    for model_cls, key, label in variants:
        print("--- {} ---".format(label))
        model = train_one(model_cls, key, label, train_loader, val_loader, epochs, lr, seed, 1e-4)
        result = evaluate_model(model, test_low, test_high)
        result["name"] = label; result["key"] = key
        all_results.append(result)
        torch.save(model.state_dict(), os.path.join(save_dir, "{}.pth".format(key)))

    print("")
    print("=" * 80)
    print("{:25s} {:>8s} {:>8s} {:>8s} {:>10s} {:>10s}".format(
        "变体", "PSNR", "SSIM", "参数量", "估算FLOPs(M)", "推理ms"))
    print("-" * 80)
    base_psnr = all_results[0]["psnr"]
    for r in all_results:
        d = r["psnr"] - base_psnr
        print("{:25s} {:7.2f}{:+5.2f} {:7.4f} {:>6,}  {:>8.2f}  {:>8.2f}".format(
            r["name"], r["psnr"], d, r["ssim"], r["params"], r["flops_estimated"], r["time_ms"]))
    print("=" * 80)

    with open(os.path.join(save_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": 2, "data_root": os.path.abspath(data_root),
                   "seed": seed, "epochs": epochs, "batch_size": batch_size,
                   "learning_rate": lr, "image_size": image_size,
                   "train_files": sorted(train_ds.filenames),
                   "val_files": sorted(val_ds.filenames), "test_files": list(test_files),
                   "train_pairs_sha256": hash_pairs(train_low, train_high, train_ds.filenames),
                   "test_pairs_sha256": hash_pairs(test_low, test_high, test_files),
                   "val_pairs_sha256": hash_pairs(train_low, train_high, val_ds.filenames),
                   "results": all_results}, f, ensure_ascii=False, indent=2)
    print("结果: {}".format(save_dir))
    return all_results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default=None)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image_size", type=int, default=256)
    args = p.parse_args()
    run_ablation(args.data_root, args.epochs, args.batch_size, args.lr, args.seed, args.image_size)
