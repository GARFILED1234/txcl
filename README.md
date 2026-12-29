========================================
  暗图像增强大作业 - 使用指南
========================================

环境要求:
  Python 3.8+, torch, torchvision, opencv-python,
  numpy, scipy, scikit-image, matplotlib, tqdm

安装:
  pip install torch torchvision opencv-python numpy scipy scikit-image matplotlib tqdm

----------------------------------------
  项目结构
----------------------------------------
src/
  models.py      - Zero-DCE + 改进版(CBAM+多尺度空洞卷积)
  losses.py      - Zero-DCE损失 + SSIM辅助损失
  dataset.py     - 数据加载器(同步增强+验证集划分)
  traditional.py - 直方图均衡化/Gamma矫正/CLAHE
  metrics.py     - PSNR/SSIM/NIQE简化版/BRISQUE简化版
  train.py       - 训练(统一L1+SSIM损失+验证集)
  main.py        - 一键推理+评价(权重缺失报错)
  ablation.py    - 消融实验(独立训练4个变体)
  visualize.py   - 对比图+柱状图+训练曲线
  gen_data.py    - 合成数据(输出到data/synthetic)

data/
  synthetic/     - 合成数据(仅用于代码验证)
  LOL/           - 真实LOL数据集(需自行下载)

----------------------------------------
  快速开始
----------------------------------------

1. 生成合成数据:
   python src/gen_data.py

2. 训练Zero-DCE:
   python src/train.py --model zerodce --epochs 30

3. 训练改进Zero-DCE:
   python src/train.py --model improved_zerodce --epochs 30

4. 推理+评价:
   python src/main.py

5. 可视化:
   python src/visualize.py

6. 消融实验(可选):
   python src/ablation.py --epochs 20

----------------------------------------
  已修复的问题
----------------------------------------
[OK] 1. 数据增强同步 - 翻转和旋转使用相同随机参数
[OK] 2. 合成数据明确标注 - 目录改名为data/synthetic
[OK] 3. 指标标注简化版 - NIQE/BRISQUE标注为简化实现
[OK] 4. 感知损失说明 - 文档注明未使用原因
[OK] 5. VGG硬编码移除 - 不再依赖固定路径
[OK] 6. 独立验证集 - train.py自动划分15%验证集
[OK] 7. 消融实验完整 - ablation.py独立训练4变体
[OK] 8. 训练条件统一 - Zero-DCE和改进版均用L1+SSIM
[OK] 9. 权重缺失报错 - main.py检查权重存在才推理
[OK] 10. GPU计时同步 - cuda.synchronize()精确计时

----------------------------------------
  未修改的已知局限（报告中说明即可）
----------------------------------------
- 合成数据仅用于代码验证，正式实验请用真实LOL数据集
- NIQE/BRISQUE为简化实现，非标准算法
- CPU训练速度较慢，建议有GPU再跑完整实验
- 感知损失因速度原因未启用，L1+SSIM已满足需求
