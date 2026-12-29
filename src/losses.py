# 暗图像增强 - 损失函数定义
# 包含: Zero-DCE损失 和 改进版复合损失

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ZeroDCELoss(nn.Module):
    # Zero-DCE原始损失: 空间一致性 + 曝光控制 + 颜色恒常 + 光照平滑
    def __init__(self):
        super().__init__()

    def spatial_consistency_loss(self, enhanced, original):
        # 空间一致性: 增强后相邻像素关系应保持一致
        # 使用左右和上下差分
        enhanced_gray = torch.mean(enhanced, dim=1, keepdim=True)
        original_gray = torch.mean(original, dim=1, keepdim=True)

        # 左右邻域差分
        d_left_e = enhanced_gray[:, :, :, :-1] - enhanced_gray[:, :, :, 1:]
        d_left_o = original_gray[:, :, :, :-1] - original_gray[:, :, :, 1:]

        # 上下邻域差分
        d_up_e = enhanced_gray[:, :, :-1, :] - enhanced_gray[:, :, 1:, :]
        d_up_o = original_gray[:, :, :-1, :] - original_gray[:, :, 1:, :]

        # 空间一致性: 差分的L1距离
        loss_left = torch.mean((d_left_e - d_left_o).abs())
        loss_up = torch.mean((d_up_e - d_up_o).abs())

        return loss_left + loss_up

    def exposure_control_loss(self, enhanced, E=0.6, patch_size=16):
        # 曝光控制: 局部区域平均亮度应接近E
        enhanced_gray = torch.mean(enhanced, dim=1, keepdim=True)

        # 均值池化模拟局部区域
        kernel = torch.ones(1, 1, patch_size, patch_size).to(enhanced.device) / (patch_size ** 2)
        local_mean = F.conv2d(enhanced_gray, kernel, stride=patch_size)

        # 与目标曝光的MSE
        loss = torch.mean((local_mean - E) ** 2)
        return loss

    def color_constancy_loss(self, enhanced):
        # 颜色恒常: RGB三通道均值应接近
        mean_r = torch.mean(enhanced[:, 0:1, :, :])
        mean_g = torch.mean(enhanced[:, 1:2, :, :])
        mean_b = torch.mean(enhanced[:, 2:3, :, :])

        # 三通道两两差异求和
        loss = (mean_r - mean_g) ** 2 + (mean_r - mean_b) ** 2 + (mean_g - mean_b) ** 2
        return loss

    def illumination_smoothness_loss(self, A):
        # 光照平滑: 曲线参数在空间上应平滑
        # 计算水平和垂直梯度
        grad_h = A[:, :, :, :-1] - A[:, :, :, 1:]
        grad_v = A[:, :, :-1, :] - A[:, :, 1:, :]

        loss = torch.mean(grad_h.abs()) + torch.mean(grad_v.abs())
        return loss

    def forward(self, enhanced, original, A):
        loss_spa = self.spatial_consistency_loss(enhanced, original)
        loss_exp = self.exposure_control_loss(enhanced)
        loss_col = self.color_constancy_loss(enhanced)
        loss_illum = self.illumination_smoothness_loss(A)

        # 加权组合
        total_loss = loss_spa + 10 * loss_exp + 5 * loss_col + 200 * loss_illum
        return total_loss, {
            'spatial': loss_spa.item(),
            'exposure': loss_exp.item(),
            'color': loss_col.item(),
            'illum': loss_illum.item()
        }


class ImprovedLoss(nn.Module):
    # 改进版复合损失: L1 + SSIM + 感知损失 + Zero-DCE原始损失
    def __init__(self, device='cpu'):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.dce_loss = ZeroDCELoss()

        # 感知损失使用预训练VGG16
        vgg = models.vgg16(pretrained=False)
        # 加载预训练权重
        try:
            vgg.load_state_dict(torch.load(
                'C:/Users/30484/.cache/torch/hub/checkpoints/vgg16-397923af.pth',
                weights_only=True))
        except:
            try:
                vgg = models.vgg16(weights='DEFAULT')
            except:
                pass

        # 取VGG16的relu2_2层输出作为感知特征
        self.vgg_features = nn.Sequential(*list(vgg.features[:9])).to(device)
        for param in self.vgg_features.parameters():
            param.requires_grad = False
        self.vgg_features.eval()

    def ssim_loss(self, img1, img2, window_size=11):
        # 简化SSIM损失 = 1 - SSIM
        # 使用高斯滤波模拟
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        # 均值
        kernel = torch.ones(1, 1, window_size, window_size).to(img1.device) / (window_size ** 2)
        kernel = kernel.repeat(3, 1, 1, 1)

        mu1 = F.conv2d(img1, kernel, groups=3, padding=window_size // 2)
        mu2 = F.conv2d(img2, kernel, groups=3, padding=window_size // 2)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, kernel, groups=3, padding=window_size // 2) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, kernel, groups=3, padding=window_size // 2) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, kernel, groups=3, padding=window_size // 2) - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return 1 - torch.mean(ssim_map)

    def perceptual_loss(self, enhanced, target):
        # 感知损失: VGG特征空间的L1距离
        enh_features = self.vgg_features(enhanced)
        target_features = self.vgg_features(target)
        return F.l1_loss(enh_features, target_features)

    def forward(self, enhanced, original, A, target=None):
        loss_dict = {}

        # L1重建损失 (需要GT)
        if target is not None:
            loss_l1 = self.l1_loss(enhanced, target)
            loss_dict['l1'] = loss_l1.item()
        else:
            loss_l1 = 0

        # SSIM损失 (需要GT)
        if target is not None:
            loss_ssim = self.ssim_loss(enhanced, target)
            loss_dict['ssim'] = loss_ssim.item()
        else:
            loss_ssim = 0

        # 感知损失 (需要GT)
        if target is not None:
            loss_perc = self.perceptual_loss(enhanced, target)
            loss_dict['perceptual'] = loss_perc.item()
        else:
            loss_perc = 0

        # Zero-DCE原始损失 (无需GT)
        loss_dce, dce_components = self.dce_loss(enhanced, original, A)
        for k, v in dce_components.items():
            loss_dict[f'dce_{k}'] = v

        # 复合损失加权
        if target is not None:
            total_loss = loss_l1 + 0.5 * loss_ssim + 0.1 * loss_perc + 0.1 * loss_dce
        else:
            total_loss = loss_dce

        loss_dict['total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        return total_loss, loss_dict
