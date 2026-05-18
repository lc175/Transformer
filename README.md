# Transformer

本项目用于手写实现一个基于 Transformer Encoder 的中文文本分类模型，并在 `ChnSentiCorp_htl_all` 酒店评论数据集上完成二分类实验。

项目目标：
- 理解 Transformer Encoder 的核心结构
- 手写实现注意力机制、前馈网络、位置编码与编码器堆叠
- 完成中文文本分类训练、验证、测试流程
- 支持多次随机种子运行，并统计测试结果均值和方差

## 项目结构

```text
Transformer/
├─ data/
│  └─ ChnSentiCorp_htl_all.csv
├─ encoder.py
├─ classifier.py
├─ vocab.py
├─ dataset.py
├─ train.py
├─ weekly_report_05.md
└─ README.md
```

### 文件说明

- `encoder.py`：手写 Transformer Encoder 核心模块
- `classifier.py`：基于 Encoder 的文本分类模型
- `vocab.py`：词表构建与文本编码
- `dataset.py`：文本分类数据集封装
- `train.py`：训练、验证、测试脚本
- `data/ChnSentiCorp_htl_all.csv`：酒店评论数据集
- `weekly_report_05.md`：阶段性学习与实验记录

## 数据集

本项目默认使用 `ChnSentiCorp_htl_all.csv`，文件格式如下：

```text
label,review
1,这个酒店很好...
0,服务太差了...
```

其中：
- `label`：类别标签，0/1 二分类
- `review`：文本内容

数据文件默认放在：

```text
Transformer/data/ChnSentiCorp_htl_all.csv
```

## 环境依赖

建议使用 Python 3.10+。

主要依赖：
- `torch`
- 标准库：`argparse`、`csv`、`random`、`math`、`os`

如需安装 PyTorch，请根据你的 CUDA 版本选择合适的安装方式。

## 运行方式

直接运行训练脚本：

```bash
python Transformer/train.py
```

如果想调整参数，可使用命令行方式覆盖默认值，例如：

```bash
python Transformer/train.py --epochs 20 --batch-size 16 --runs 5 --hidden 128 --nb-heads 4
```

如果没有 GPU，也可以直接运行，脚本会自动使用 CPU。

## 训练流程

当前训练脚本包含以下步骤：

1. 读取 CSV 数据集
2. 按 `8:1:1` 划分训练集、验证集、测试集
3. 使用训练集构建词表
4. 将文本转为 `input_ids` 和 `attention_mask`
5. 训练 Transformer 文本分类模型
6. 根据验证集准确率保存每个 seed 下的最佳模型
7. 在测试集上评估最佳模型
8. 对多次运行结果计算均值和标准差

## 可调超参数

训练脚本中的主要参数如下：

- `--data-path`：数据集路径
- `--seed`：随机种子
- `--epochs`：训练轮数
- `--lr`：学习率
- `--weight-decay`：权重衰减
- `--batch-size`：批大小
- `--max-len`：最大序列长度
- `--hidden`：模型隐藏维度
- `--nb-heads`：注意力头数
- `--d-ff`：前馈网络维度
- `--num-layers`：Encoder 层数
- `--dropout`：Dropout 比率
- `--patience`：早停耐心值
- `--min-epochs`：最少训练轮数
- `--runs`：重复运行次数

示例：

```bash
python Transformer/train.py --runs 5 --epochs 20 --batch-size 16 --max-len 128
```

## 输出结果

训练过程中会输出每个 epoch 的：
- `train_loss`
- `train_acc`
- `val_loss`
- `val_acc`

每个 run 结束后会输出：
- `Test loss`
- `Test acc`

多次运行结束后会输出最终统计结果：
- 测试集损失均值 ± 标准差
- 测试集准确率均值 ± 标准差

## 当前实验结论

在 `ChnSentiCorp_htl_all` 数据集上，这个手写 Transformer Encoder 能够完成中文文本二分类任务，并取得稳定的实验结果。后续还可以继续尝试：

- 调整模型深度与隐藏维度
- 尝试不同 pooling 方式
- 加入学习率调度器
- 引入更强的正则化策略
- 与其他文本分类模型进行对比

## 说明

本项目主要用于学习和实践 Transformer Encoder 的实现与应用，后续会持续完善。
