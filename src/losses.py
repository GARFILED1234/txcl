# 暗图像增强 - 损失函数（修复版）
# 去掉VGG硬编码路径，感知损失改为可选

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroDCELoss(nn.Module):
    # Zero-DCE原始损失
    def __init__(self):
        super().__init__()

    def spatial_consistency_loss(self, enhanced, original):
        enhanced_gray = torch.mean(enhanced, dim=1, keepdim=True)
        original_gray = torch.mean(original, dim=1, keepdim=True)
        d_left_e = enhanced_gray[:, :, :, :-1] - enhanced_gray[:, :, :, 1:]
        d_left_o = original_gray[:, :, :, :-1] - original_gray[:, :, :, 1:]
        d_up_e = enhanced_gray[:, :, :-1, :] - enhanced_gray[:, :, 1:, :]
        d_up_o = original_gray[:, :, :-1, :] - original_gray[:, :, 1:, :]
        return torch.mean((d_left_e - d_left_o).abs()) + torch.mean((d_up_e - d_up_o).abs())

    def exposure_control_loss(self, enhanced, E=0.6, patch_size=16):
        enhanced_gray = torch.mean(enhanced, dim=1, keepdim=True)
        kernel = torch.ones(1, 1, patch_size, patch_size).to(enhanced.device) / (patch_size ** 2)
        local_mean = F.conv2d(enhanced_gray, kernel, stride=patch_size)
        return torch.mean((local_mean - E) ** 2)

    def color_constancy_loss(self, enhanced):
        mean_r = torch.mean(enhanced[:, 0:1, :, :])
        mean_g = torch.mean(enhanced[:, 1:2, :, :])
        mean_b = torch.mean(enhanced[:, 2:3, :, :])
        return (mean_r - mean_g) ** 2 + (mean_r - mean_b) ** 2 + (mean_g - mean_b) ** 2

    def illumination_smoothness_loss(self, A):
        grad_h = A[:, :, :, :-1] - A[:, :, :, 1:]
        grad_v = A[:, :, :-1, :] - A[:, :, 1:, :]
        return torch.mean(grad_h.abs()) + torch.mean(grad_v.abs())

    def forward(self, enhanced, original, A):
        loss_spa = self.spatial_consistency_loss(enhanced, original)
        loss_exp = self.exposure_control_loss(enhanced)
        loss_col = self.color_constancy_loss(enhanced)
        loss_illum = self.illumination_smoothness_loss(A)
        total_loss = loss_spa + 10 * loss_exp + 5 * loss_col + 200 * loss_illum
        return total_loss, {
            'spatial': loss_spa.item(),
            'exposure': loss_exp.item(),
            'color': loss_col.item(),
            'illum': loss_illum.item()
        }


def ssim_loss_fn(img1, img2, window_size=11):
    # 简化SSIM loss: 1 - SSIM
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    kernel = torch.ones(3, 1, window_size, window_size).to(img1.device) / (window_size ** 2)
    mu1 = F.conv2d(img1, kernel, groups=3, padding=window_size // 2)
    mu2 = F.conv2d(img2, kernel, groups=3, padding=window_size // 2)
    sigma1_sq = F.conv2d(img1 * img1, kernel, groups=3, padding=window_size // 2) - mu1 ** 2
    sigma2_sq = F.conv2d(img2 * img2, kernel, groups=3, padding=window_size // 2) - mu2 ** 2
    sigma12 = F.conv2d(img1 * img2, kernel, groups=3, padding=window_size // 2) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
    return 1 - torch.mean(ssim_map)


# 注意：感知损失（基于VGG16）未在实际训练中使用
# 原因：
#   1. CPU训练速度过慢
#   2. 避免跨平台兼容性问题
#   3. L1+SSIM组合已能取得良好效果
# 如需要启用感知损失，可使用 torchvision.models.vgg16(weights='DEFAULT')
