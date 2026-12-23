# CenterFusion 优化阶段总结

## 一阶段优化

本阶段围绕 CenterFusion 的预训练续训、视锥关联和雷达融合展开，保留 DLA-34 视觉骨干作为起点，逐步调整检测头、Neck 和雷达关联。目标是建立可复现的图像与雷达融合训练流程，并观察冻结骨干条件下的优化空间。

### 优化思路

```text
RGB -> DLA-34 -> Stage 1 检测与深度 -> 雷达视锥关联 -> Stage 2 融合检测
                                      └-> 逐点软关联 -> 加权雷达特征
```

- 将自适应 ROI 用于视锥深度门控，并支持模拟推理时深度偏差的训练配置。
- 通过逐步解冻 IDAUp、DLAUp 和融合检测头，观察预训练权重续训的稳定性。
- 增加逐雷达点软关联，综合图像位置、雷达深度残差和轻量语义相似度生成关联权重。
- 训练时以 GT 提案和预测提案混合起步，并在三轮训练内将 GT 提案概率从 0.50 降至 0.00，逐步对齐推理输入。
- 对照 CenterFusion 和 TransFusion 的公开实现后，保留本项目的图像提案与雷达回波关联形式，没有移植 TransFusion 的 Hungarian 查询分配。

## 验证思路

1. 使用完整 nuScenes train 训练，按配置保存每轮权重并运行验证 loss。
2. 导出完整验证集预测，计算 nuScenes detection 指标 NDS、mAP 和 TP 误差。
3. 在相同验证集结果口径下与 IDAUp 和前一轮软关联结果比较。
4. 额外记录目标中心深度误差，按距离区间检查远距离误差变化。

完整验证集包括 36,114 张图像。本轮自定义评估导出预测后计算指标，绕过官方可视化因缺少部分 `LIDAR_TOP` 文件而反复失败的问题。

## 验证结果

| 方案 | NDS ↑ | mAP ↑ | mATE ↓ | mAVE ↓ | mAOE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| IDAUp 微调 | 44.8019 | 31.1278 | 0.7105 | 0.4970 | 0.4547 |
| 静态软关联 | 44.8019 | 31.1278 | 0.7105 | 0.4970 | 0.4547 |
| 软关联提案调度 | 45.2969 | 31.3652 | 0.7150 | 0.4606 | 0.4550 |

软关联提案调度相对 IDAUp 结果的 NDS 增加 0.4950 个百分点，mAP 增加 0.2374 个百分点，mAVE 降低 0.0364 m/s，mATE 则增加 0.0045 m。相对静态软关联，变化幅度较小。

目标中心深度 MAE 从基线记录的 `depth2 3.0787 m` 变为本轮 `3.0152 m`。该数值是在 GT 目标中心取样所得，不能代表预测框深度误差或雷达关联成功率。关联本身仍依赖第一阶段预测框和深度，远距离深度误差与雷达杂波是后续需要单独分析的限制因素。

### 训练配置

本轮配置为 `configs/Centerfusion_Middle_SoftJoint_Scheduled_3epochs.yaml`，训练起点为上一轮软关联模型。骨干网络和 Neck 保持冻结，检测头与软关联模块参与训练。GT 提案概率按 epoch 设置为 `0.50`、`0.25`、`0.00`。

训练输出目录：

```text
output/CenterFusion_SoftJoint_Scheduled_3epochs/2026-12-23-01-59/
```

最终权重：

```text
output/CenterFusion_SoftJoint_Scheduled_3epochs/2026-12-23-01-59/model_3.pt
```

## 运行命令

所有训练命令从仓库根目录并在 `centerfusion` Conda 环境中执行。

```bash
conda activate centerfusion

# 从既有软关联权重继续训练三个 epoch
python src/main.py \
  --cfg configs/Centerfusion_Middle_SoftJoint_Scheduled_3epochs.yaml
```

配置中的 `MODEL.LOAD_DIR` 指向前一轮软关联权重。复现实验前需将该路径改为本地已有 checkpoint。

```bash
# 检查本轮主要 Python 模块的语法
python -m compileall -q \
  src/lib/config/default.py \
  src/lib/config/utils.py \
  src/lib/model/modelWithLoss.py \
  src/lib/model/networks/softAssociation.py
```

