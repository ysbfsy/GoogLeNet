# GoogLeNet 水果分类

用 PyTorch 从零实现的 GoogLeNet（Inception v1），在 5 类水果数据集上训练。

## 结果

| 项目 | 内容 |
| --- | --- |
| 数据集 | 苹果、香蕉、葡萄、橙、梨，共 1684 张，约 9:1 划分训练集与测试集 |
| 模型 | 9 个 Inception 模块，约 5.9M 参数，输入 224×224 |
| 训练 | Adam，学习率 1e-3，batch 128，50 个 epoch |
| 结果 | 验证集准确率 90%，最高 94%（第 40 个 epoch） |

![训练曲线](train_curve.png)

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `model.py` | GoogLeNet 与 Inception 模块定义 |
| `model_train.py` | 训练脚本，含数据划分、验证与曲线绘制 |
| `model_test.py` | 测试脚本，逐张输出预测类别与真实类别 |
| `mean_std.py` | 统计数据集各通道的均值与方差 |
| `data_partitioning.py` | 按类别把图片划分为训练集与测试集 |
| `draw_1.py` | 绘制训练曲线 |
| `try.py` | 单张图片推理示例 |

## 运行

```bash
pip install torch torchvision matplotlib pandas numpy sympy
python model_train.py
python model_test.py
```

训练开始前需要把图片按 `data/train/<类别>/` 和 `data/test/<类别>/` 组织好，可以先用 `data_partitioning.py` 划分。

## 样例图片

| 苹果 | 香蕉 | 葡萄 | 橙 | 梨 |
| --- | --- | --- | --- | --- |
| ![苹果](samples/apple.jpg) | ![香蕉](samples/banana.jpg) | ![葡萄](samples/grape.jpg) | ![橙](samples/orange.jpg) | ![梨](samples/pear.jpg) |

## 数据与权重

仓库中没有放原始图片和模型权重，合计约 315MB，超出了方便上传的体积。需要完整数据可以在本地按上面的结构重新组织。
