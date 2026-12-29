# 暗图像增强 - 网络模型定义
# 包含: Zero-DCE 和 改进版 Zero-DCE (CBAM + 多尺度空洞卷积)

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== CBAM注意力模块 ====================
class ChannelAttention(nn.Module):
    # 通道注意力: 关注哪些通道更重要
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    # 空间注意力: 关注哪些位置更重要
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(out))


class CBAM(nn.Module):
    # CBAM: 通道注意力 + 空间注意力
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        x = x * self.channel_att(x)
        x = x * self.spatial_att(x)
        return x


# ==================== 多尺度空洞卷积模块 ====================
class MultiScaleDilatedConv(nn.Module):
    # 多尺度空洞卷积: 不同膨胀率并行提取特征
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, dilation=1)
        self.conv2 = nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(in_ch, out_ch, 3, padding=3, dilation=3)
        self.fusion = nn.Conv2d(out_ch * 3, out_ch, 1)

    def forward(self, x):
        f1 = F.relu(self.conv1(x))
        f2 = F.relu(self.conv2(x))
        f3 = F.relu(self.conv3(x))
        out = torch.cat([f1, f2, f3], dim=1)
        return self.fusion(out)


# ==================== 基础 Zero-DCE ====================
class ZeroDCE(nn.Module):
    # Zero-DCE: 零参考深度曲线估计网络
    # 输入暗图, 输出一组曲线参数图(迭代8次)
    def __init__(self, curve_iterations=8):
        super().__init__()
        self.curve_iterations = curve_iterations

        # 编码器: 7个卷积层, 逐步提取特征
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv5 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv6 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv7 = nn.Conv2d(64, 3 * curve_iterations, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        f1 = self.relu(self.conv1(x))
        f2 = self.relu(self.conv2(f1))
        f3 = self.relu(self.conv3(f2))
        f4 = self.relu(self.conv4(f3))
        f5 = self.relu(self.conv5(torch.cat([f3, f4], dim=1)))
        f6 = self.relu(self.conv6(torch.cat([f2, f5], dim=1)))
        # 输出曲线参数 A, 形状 (B, 3*N, H, W)
        A = torch.tanh(self.conv7(torch.cat([f1, f6], dim=1)))
        return A

    def enhance(self, x, A=None):
        # 迭代应用亮度增强曲线
        # LE(I; A) = I + A * I * (1 - I)
        if A is None:
            A = self.forward(x)
        B, _, H, W = x.shape
        A_split = torch.split(A, 3, dim=1)  # 每3通道一组

        enhanced = x
        for i in range(self.curve_iterations):
            alpha = A_split[i]
            enhanced = enhanced + alpha * enhanced * (1 - enhanced)
        return enhanced


# ==================== 改进版 Zero-DCE ====================
class ImprovedZeroDCE(nn.Module):
    # 改进Zero-DCE: CBAM注意力 + 多尺度空洞卷积 + 增强loss
    def __init__(self, curve_iterations=8):
        super().__init__()
        self.curve_iterations = curve_iterations

        # 编码器卷积
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 3, padding=1)

        # 改进1: CBAM注意力模块
        self.cbam1 = CBAM(32)
        self.cbam2 = CBAM(32)

        # 改进2: 多尺度空洞卷积替换普通卷积
        self.msdc = MultiScaleDilatedConv(32, 32)

        self.conv5 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv6 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv7 = nn.Conv2d(64, 3 * curve_iterations, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        f1 = self.relu(self.conv1(x))
        f2 = self.relu(self.conv2(f1))
        f3 = self.relu(self.conv3(f2))
        f4 = self.relu(self.conv4(f3))

        # 插入CBAM和多尺度空洞卷积
        f4 = self.cbam1(f4)
        f4 = self.msdc(f4)

        f5 = self.relu(self.conv5(torch.cat([f3, f4], dim=1)))
        f5 = self.cbam2(f5)
        f6 = self.relu(self.conv6(torch.cat([f2, f5], dim=1)))

        A = torch.tanh(self.conv7(torch.cat([f1, f6], dim=1)))
        return A

    def enhance(self, x, A=None):
        # 与ZeroDCE相同的增强方式
        if A is None:
            A = self.forward(x)
        B, _, H, W = x.shape
        A_split = torch.split(A, 3, dim=1)

        enhanced = x
        for i in range(self.curve_iterations):
            alpha = A_split[i]
            enhanced = enhanced + alpha * enhanced * (1 - enhanced)
        return enhanced


def count_parameters(model):
    # 统计模型参数量
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
