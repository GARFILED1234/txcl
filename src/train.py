# 暗图像增强 - 训练脚本 (最终版)

import os, sys, json, time, random, numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import ZeroDCE, ImprovedZeroDCE, count_parameters
from losses import ssim_loss_fn
from dataset import _FilteredDataset
from metrics import calculate_psnr, calculate_ssim
from common import list_image_files, resolve_data_root, check_data_pairing
from experiment_utils import hash_pairs
import cv2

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


def validate_full(model, loader, device):
    model.eval()
    l1 = nn.L1Loss()
    total_loss, total_psnr, total_ssim, count = 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for low, high, _ in loader:
            low, high = low.to(device), high.to(device)
            A = model(low)
            enhanced = model.enhance(low, A)
            # 验证 batch_size=1，与训练目标的逐样本损失定义一致
            loss = l1(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)
            total_loss += loss.item() * enhanced.size(0)
            for i in range(enhanced.size(0)):
                eb = cv2.cvtColor(
                    np.clip(enhanced[i].cpu().permute(1,2,0).numpy()*255,0,255).astype(np.uint8),
                    cv2.COLOR_RGB2BGR)
                gb = cv2.cvtColor(
                    np.clip(high[i].cpu().permute(1,2,0).numpy()*255,0,255).astype(np.uint8),
                    cv2.COLOR_RGB2BGR)
                total_psnr += calculate_psnr(eb, gb)
                total_ssim += calculate_ssim(eb, gb)
                count += 1
    if count == 0:
        return 0, 0, 0
    return total_loss / count, total_psnr / count, total_ssim / count


def train_model(model_type, data_root, epochs=30, batch_size=8,
                lr=1e-4, image_size=256, val_ratio=0.15, seed=42):

    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs、batch_size必须为正整数，lr必须大于0")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio 必须在0和1之间")
    set_seed(seed)

    train_low = os.path.join(data_root, "train", "low")
    train_high = os.path.join(data_root, "train", "high")
    all_files = check_data_pairing(train_low, train_high, min_pairs=2)
    if len(all_files) < 2:
        raise ValueError("训练数据不足: 至少需要2对图像 (当前{}对)".format(len(all_files)))

    rng = random.Random(seed)
    all_files = list(all_files)
    rng.shuffle(all_files)
    val_count = max(1, int(len(all_files) * val_ratio))
    train_files = set(all_files[val_count:])
    val_files = set(all_files[:val_count])

    train_dataset = _FilteredDataset(train_low, train_high, train_files, image_size, True, seed)
    # 验证集保留原始分辨率，与最终测试评价口径一致
    val_dataset = _FilteredDataset(train_low, train_high, val_files, None, False)

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available(),
                              generator=train_generator)
    val_loader = DataLoader(val_dataset, batch_size=1,
                            shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    print("训练: {}  验证: {}  seed: {}".format(len(train_dataset), len(val_dataset), seed))

    model_classes = {"zerodce": ZeroDCE, "improved_zerodce": ImprovedZeroDCE}
    if model_type not in model_classes:
        raise ValueError("不支持的模型类型: {}".format(model_type))
    ModelClass = model_classes[model_type]
    model = ModelClass().to(device)
    print("模型: {}  参数: {:,}".format(model_type, count_parameters(model)))
    print("损失: L1+0.5*SSIM  lr: {}  epochs: {}".format(lr, epochs))

    l1_loss = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    save_dir = os.path.join("models", model_type, "seed_{}".format(seed))
    os.makedirs(save_dir, exist_ok=True)

    best_val_psnr = float("-inf")
    best_epoch = 0
    best_state_dict = None
    history = {"epoch": [], "train_loss": [], "val_loss": [],
               "val_psnr": [], "val_ssim": []}

    for epoch in range(1, epochs + 1):
        train_dataset.set_epoch(epoch)
        model.train()
        train_loss, train_samples = 0.0, 0
        pbar = tqdm(train_loader, desc="E{}/{}".format(epoch, epochs), leave=False)
        for low, high, _ in pbar:
            low, high = low.to(device), high.to(device)
            optimizer.zero_grad()
            A = model(low)
            enhanced = model.enhance(low, A)
            loss = l1_loss(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * low.size(0)
            train_samples += low.size(0)
            pbar.set_postfix({"loss": "{:.4f}".format(loss.item())})
        scheduler.step()
        train_loss /= max(train_samples, 1)
        val_loss, val_psnr, val_ssim = validate_full(model, val_loader, device)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)
        history["val_ssim"].append(val_ssim)

        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            best_epoch = epoch
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print("E{}/{}  train={:.4f}  val_loss={:.4f}  val_psnr={:.2f}  val_ssim={:.4f}".format(
                epoch, epochs, train_loss, val_loss, val_psnr, val_ssim))

    if best_state_dict is None or best_epoch < 1:
        raise RuntimeError("训练未产生有效的最佳模型权重")

    save_path = os.path.join(save_dir, "best.pth")
    train_config = {
        "data_root": os.path.abspath(data_root), "image_size": image_size,
        "seed": seed, "augmentation": "deterministic_per_sample_per_epoch",
        "train_files": sorted(train_files), "val_files": sorted(val_files),
        "train_pairs_sha256": hash_pairs(train_low, train_high, train_files),
        "val_pairs_sha256": hash_pairs(train_low, train_high, val_files),
        "loss": "L1(mean) + 0.5*SSIM", "batch_size": batch_size,
        "learning_rate": lr, "epochs": epochs, "val_ratio": val_ratio,
        "weight_decay": 1e-4, "optimizer": "Adam", "scheduler": "CosineAnnealingLR",
        "train_count": len(train_dataset), "val_count": len(val_dataset),
    }
    torch.save({
        "epoch": best_epoch, "seed": seed, "model_type": model_type,
        "model_state_dict": best_state_dict,
        "val_psnr": float(best_val_psnr),
        "val_ssim": float(history["val_ssim"][best_epoch - 1]),
        "config": train_config,
    }, save_path)
    torch.save({
        "epoch": epochs, "seed": seed, "model_type": model_type,
        "model_state_dict": model.state_dict(), "config": train_config,
    }, os.path.join(save_dir, "last.pth"))
    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f)

    model.load_state_dict(best_state_dict)
    print("完成! best_epoch={}  best_psnr={:.2f}dB  -> {}".format(
        best_epoch, best_val_psnr, save_path))
    return model, history, best_val_psnr


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="zerodce",
                   choices=["zerodce", "improved_zerodce"])
    p.add_argument("--data_root", type=str, default=None,
                   help="默认: data/LOL > data/synthetic")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args()

    args.data_root = resolve_data_root(args.data_root, "train")
    print("数据: {}".format(args.data_root))
    if args.data_root == "data/synthetic":
        print("注意: 合成数据仅用于代码验证")

    all_best_psnrs = []
    for i in range(args.repeat):
        seed = args.seed + i
        print("")
        print("=" * 50)
        print("实验 {}/{}  model={}  seed={}".format(i+1, args.repeat, args.model, seed))
        print("=" * 50)
        _, _, best_psnr = train_model(args.model, args.data_root, args.epochs,
                                       args.batch_size, args.lr, args.image_size,
                                       seed=seed)
        all_best_psnrs.append(best_psnr)

    if args.repeat > 1:
        print("")
        print("多次实验统计 (最佳PSNR):")
        for s, psnr in zip(range(args.seed, args.seed+args.repeat), all_best_psnrs):
            print("  seed={}: {:.2f} dB".format(s, psnr))
        print("  均值: {:.2f} +- {:.2f} dB".format(
            np.mean(all_best_psnrs), np.std(all_best_psnrs)))
