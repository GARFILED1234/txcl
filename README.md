========================================
  暗图像增强大作业 - 操作指南
========================================

项目路径: D:\图像处理\大作业
Python环境: .venv\Scripts\python.exe

----------------------------------------
  一、项目结构
----------------------------------------
src/
  models.py        - Zero-DCE + 改进版(含CBAM+多尺度空洞卷积)
  losses.py        - Zero-DCE损失 + 复合损失(L1+SSIM+感知)
  dataset.py       - LOL数据加载器
  traditional.py   - 直方图均衡化/Gamma矫正/CLAHE
  metrics.py       - PSNR/SSIM/NIQE/BRISQUE评价指标
  train.py         - 训练脚本(通用)
  gen_data.py      - 合成暗光数据
  eval_quick.py    - 快速评价脚本
  ablation.py      - 消融实验脚本
  visualize.py     - 可视化对比图
  main.py          - 主运行脚本

models/            - 训练好的模型权重
  zerodce_best.pth           - Zero-DCE (30 epoch)
  improved_zerodce_best.pth  - 改进版 (best)
  improved_zerodce_epoch*.pth - 改进版各阶段

data/LOL/          - 数据集
results/images/    - 各方法增强结果

----------------------------------------
  二、快速开始（你已经做完的步骤）
----------------------------------------

[1] 激活环境:
    D:\图像处理\大作业\.venv\Scripts\activate

[2] 生成合成数据:
    python src/gen_data.py
    -> 200训练对 + 20测试对

[3] 运行传统方法:
    python -c "import sys; sys.path.insert(0,'src'); from traditional import *; ..."
    已在 results/images/ 下生成 histogram_eq, gamma, clahe

[4] 训练Zero-DCE (30 epoch):
    python src/train.py --model zerodce --epochs 30

[5] 训练改进Zero-DCE (建议30 epoch):
    python src/train.py --model improved_zerodce --epochs 30

----------------------------------------
  三、你现在需要做的
----------------------------------------

步骤1: 训练改进版到30 epoch
  用虚拟环境运行:
  D:\图像处理\大作业\.venv\Scripts\python.exe src/train.py --model improved_zerodce --epochs 30

  或如果你有GPU:
  D:\图像处理\大作业\.venv\Scripts\python.exe src/train.py --model improved_zerodce --epochs 30 --device cuda

步骤2: 推理 - 用训练好的模型增强测试图像
  先用已有的e15模型快速测试:
  D:\图像处理\大作业\.venv\Scripts\python.exe src/main.py --skip_train

步骤3: 评价
  D:\图像处理\大作业\.venv\Scripts\python.exe src/eval_quick.py

步骤4: 生成可视化对比图
  D:\图像处理\大作业\.venv\Scripts\python.exe src/visualize.py

步骤5: 消融实验（选做，加分项）
  D:\图像处理\大作业\.venv\Scripts\python.exe src/ablation.py

----------------------------------------
  四、评价指标说明
----------------------------------------
PSNR  - 峰值信噪比，越大越好(参考: >25dB好, >30dB优秀)
SSIM  - 结构相似度，越接近1越好(参考: >0.9好)
NIQE  - 无参考图像质量，越小越好
BRISQUE - 无参考图像质量，越小越好

----------------------------------------
  五、模型对比
----------------------------------------
           参数量    特点
Zero-DCE   79,416   轻量，无需配对数据训练
改进版     110,716  +CBAM注意力 +多尺度空洞卷积

改进点:
1. CBAM注意力: 通道+空间双重注意力，增强重要特征
2. 多尺度空洞卷积: dilation=1,2,3 并行提取多感受野特征
3. 复合损失: L1 + SSIM (替代原版的非配对损失，需GT)

----------------------------------------
  六、报告撰写建议
----------------------------------------
报告结构:
1. 摘要 (200字)
2. 引言 (背景+意义)
3. 方法原理
   3.1 传统方法 (直方图均衡化、Gamma矫正、CLAHE)
   3.2 Zero-DCE (深度曲线估计网络)
   3.3 改进Zero-DCE (CBAM + 多尺度空洞卷积 + 复合损失)
4. 实验设置 (数据集、评价指标、实验环境)
5. 实验结果与分析
   5.1 定量对比表 (PSNR/SSIM/NIQE/BRISQUE)
   5.2 可视化对比图
   5.3 模型复杂度对比 (参数量/推理时间)
   5.4 消融实验 (可选)
6. 结论

工作量体现:
- 3种传统方法 + 2种深度学习方法 = 5种方法
- 多评价指标 (PSNR/SSIM/NIQE/BRISQUE)
- 网络改进 (CBAM + 空洞卷积 + 复合损失)
- 可视化 + 消融实验
