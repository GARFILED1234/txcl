# 暗图像增强大作业

## 环境要求

Python 3.8+, pip install -r requirements.txt

## 项目结构

src/                      - 源代码
  models.py               - Zero-DCE + 改进版(CBAM+多尺度空洞卷积)
  losses.py                - L1+SSIM损失函数
  dataset.py               - 数据加载(同步增强+独立验证集+宽高比保持)
  traditional.py           - 传统方法(直方图均衡化/Gamma/CLAHE)
  metrics.py               - PSNR/SSIM/MSCN标准差/梯度统计量
  train.py                 - 训练(验证PSNR/SSIM+多种子+种子隔离保存)
  main.py                  - 推理+评价
  ablation.py              - 消融实验(4变体独立训练+FLOPs)
  visualize.py             - 可视化(对比图/柱状图/训练曲线/消融图)
  gen_data.py              - 合成数据生成
  eval_quick.py             - 快速评价
  experiment_utils.py      - 实验配置、数据/权重/结果哈希校验

data/synthetic/            - 合成数据(200训练+20测试，仅用于代码验证)
models/{model_type}/seed_*/ - 训练权重(按模型类型和种子隔离保存)
results/images/             - 当前工作区生成的增强结果与可视化

## 数据集

### 方式1: 合成数据(快速验证代码)
python src/gen_data.py
-> 生成 data/synthetic/ (200训练对 + 20测试对)

### 方式2: 真实LOL数据集(正式实验)
1. 下载: https://daooshee.github.io/BMVC2018website/
2. 解压后按以下结构放置:

data/LOL/
  train/
    low/    - 低光照训练图像 (our485/low/)
    high/   - 正常光训练图像 (our485/high/)
  test/
    low/    - 低光照测试图像 (eval15/low/)
    high/   - 正常光测试图像 (eval15/high/)

3. 训练时指定数据路径:
python src/train.py --model zerodce --data_root data/LOL --epochs 30

## 快速开始

1. pip install -r requirements.txt

2. python src/gen_data.py --seed 42
   （每次生成前会清理 data/synthetic 对应 low/high 目录中的旧图片，避免残留文件造成配对数量不一致）

3. python src/train.py --model zerodce --epochs 30
   python src/train.py --model improved_zerodce --epochs 30

4. python src/main.py

5. python src/visualize.py

6. (可选) python src/ablation.py --epochs 20

7. (可选) 多次重复实验:
   python src/train.py --model zerodce --epochs 30 --repeat 3

## 评价指标

| 指标 | 类型 | 方向 | 说明 |
|------|------|------|------|
| PSNR | 有参考 | 越大越好 | 峰值信噪比 |
| SSIM | 有参考 | 越近1越好 | 结构相似度 |
| MSCN标准差 | 无参考(自实现) | 越小越好 | 图像自然度统计量 |
| 梯度统计量 | 无参考(自实现) | 越小越好 | 梯度分布特征 |

注意: MSCN标准差和梯度统计量为自实现的无参考指标，非标准NIQE/BRISQUE。

## 方法对比

| 方法 | 类型 | 参数量 | 说明 |
|------|------|--------|------|
| 直方图均衡化 | 传统 | - | HSV空间V通道均衡 |
| Gamma矫正 | 传统 | - | Gamma=1.5/2.2/3.0 |
| CLAHE | 传统 | - | 自适应直方图均衡 |
| Zero-DCE风格网络 | 深度学习 | 79K | 使用曲线增强结构，监督训练 |
| 改进Zero-DCE风格网络 | 深度学习 | 111K | +CBAM注意力+多尺度空洞卷积 |

## 改进点

1. CBAM注意力: 通道+空间双重注意力机制
2. 多尺度空洞卷积: dilation=1,2,3 并行提取多感受野特征
3. 复合损失: L1重建损失 + SSIM结构损失

## 实验方法说明

本项目训练使用的是 L1 + 0.5 * SSIM 监督损失，并未使用原始 Zero-DCE 论文中的空间一致性、曝光控制、颜色恒常性和照明平滑四项非参考损失。因此，实验中的模型应表述为“采用 Zero-DCE 曲线增强结构的监督式网络”，不能表述为严格复现原始 Zero-DCE 训练方法。

消融实验中的 FLOPs 仅统计卷积和曲线增强的主要运算，未完整统计注意力池化、激活、拼接等操作，属于近似下界估算，不是完整逐算子 profiler 结果。报告中应明确标注“估算 FLOPs”。

训练集损失按样本数加权平均；验证集采用逐图像损失统计，验证集和测试集均按原始分辨率评价（验证集 batch size=1），避免只用中心裁剪选择最佳权重。数据增强由 seed、epoch 和样本索引确定，消融变体使用相同的增强序列；推理前进行预热。消融 FLOPs 按测试集中各图像的真实尺寸分别估算，再按样本数加权平均。数据配对尺寸不一致时会报错，不会自动拉伸参考图像。

每次运行 `src/main.py` 后会生成 `results/experiment_config.json`，并在 `results/runs/` 保留本次运行的配置快照。配置记录数据集、输入图像 SHA256、测试文件、实际完成的方法、输出结果 SHA256、模型权重 SHA256、最佳 epoch 和训练参数。 `visualize.py` 和 `eval_quick.py` 会校验输入与输出文件哈希，防止跨数据集或新旧结果混用。模型 checkpoint 同时保存数据划分、图像尺寸、损失函数和训练配置。

## 实验结果归档注意事项

- 合成数据集仅用于验证程序流程，不得作为 LOL 正式实验结果。
- 每次切换数据集后，应重新运行对应训练(深度学习方法)、`src/main.py` 和 `src/visualize.py`，确保各方法输出、评价表、实验配置和可视化来自同一数据集与同一次运行。
- LOL 官方测试集在本项目中为 15 对；合成测试集为 20 对。结果目录中图片数量不一致时，不应将其作为同一组实验进行比较。
- `results/images/comparison.png`、`metrics_bar.png` 和训练曲线是可视化文件；完整实验复现还需要相应的增强输出、`results/experiment_config.json`、`results/runs/` 运行快照及匹配的模型权重。
- 当前 GitHub 中历史 `results/images/<method>/` 目录曾保存 20 张合成数据输出，而最新可视化图来自 15 对 LOL 测试数据。它们属于不同实验批次，不能混合引用。正式 LOL 实验完成后，应重新生成并统一更新这些方法目录及可视化文件。


## GitHub 结果归档目录

- `results/synthetic/images/`：历史合成数据集输出（每种方法 20 张），仅用于流程验证。
- `results/LOL/images/`：本次 LOL 真实测试集（15 对）对应的对比图、指标柱状图和两条训练曲线。当前训练曲线仅有 1 个 epoch，属于流程验证结果，不是最终训练结果。
- `results/images/`：本地脚本默认输出目录。运行 `src/main.py` 和 `src/visualize.py` 后会在此目录重新生成当前实验结果；归档到 GitHub 时应按数据集区分，避免把不同批次混在一起。
