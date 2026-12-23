# nGemma

**还原 Gemma 4 的 Hyperball 几何**

[中文博客](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/zh/) · [English article](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/) · [English README](README.md) · [方法细节](docs/method.md) · [复现指南](docs/reproduce.md)

为什么在第 1 层，E4B 的 `o_proj` 和 31B 的 `gate_proj` 按宽度换算后的权重范数几乎相同？它们用了同一条随机序列中**序号为 6** 的倍率。

五款 Gemma 4 Base 共用这条序列。逐项生成倍率，再把它们从权重中消去，半径落在 1 ± 0.05% 内的投影组从 **9/967 增至 967/967**。整个过程无需用矩阵自身的实测范数做归一化。

[![Gemma 4 与 nGemma 在五款 Base 模型上的投影半径。右图将相对 1 的偏差放大 100 倍。](docs/radii.svg)](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/zh/#undo)

每条竖线表示一组投影。右图把相对 1 的偏差放大了 **100 倍**，因此还能看见 12B、26B-A4B 和 31B 中残留的轻微收缩。[绘图代码](tools/figure.py)

## 一分钟复现

[在 Colab 中运行](https://colab.research.google.com/github/ZHITENGLI/nGemma/blob/main/reproduce.ipynb) · [在 GitHub 查看笔记本](reproduce.ipynb)

笔记本直接用 JAX 和标准正态分布的分位数函数独立复现上面的结果。可以在最后一个代码单元里换个 seed 试试。在 Colab 上运行时，只需读取固定版本的 348 KiB 半径表。

准备 Python 3.10 以上版本和 NumPy 即可。仓库附带[每张矩阵的原始半径](ngemma/data/projection-radii.csv)，在 CPU 上就能重算，无需模型权重、GPU 或登录账号。

```bash
git clone https://github.com/ZHITENGLI/nGemma.git
cd nGemma
python -m pip install "numpy>=1.26"
python -m ngemma reproduce
```

| Base 模型 | 区间内的投影组，发布版 → nGemma | 区间内的矩阵，发布版 → nGemma | 消去倍率后的组平均绝对偏差 |
|:--|--:|--:|--:|
| E2B | 2 → 175 / 175 | 3 → 280 / 280 | 3.87 ppm |
| E4B | 2 → 210 / 210 | 3 → 336 / 336 | 2.89 ppm |
| 12B | 2 → 192 / 192 | 4 → 328 / 328 | 182.49 ppm |
| 26B-A4B | 1 → 150 / 150 | 1 → 7,885 / 7,885 | 84.95 ppm |
| 31B | 2 → 240 / 240 | 4 → 410 / 410 | 185.52 ppm |
| **合计** | **9 → 967 / 967** | **15 → 9,239 / 9,239** | |

共用一个标量倍率的矩阵算一组，取组内半径的中位数。9,239 张矩阵里，有 76 张 K/V 因复用浅层 KV 而不参与前向。只计实际使用的 **9,163 张**，结果也全部落在区间内。26B 的 router 和专家 down 使用向量倍率，[另行核对增益](ngemma/gains.py)。

## 换个条件再试一次

```bash
python -m ngemma explain E4B 1
python -m ngemma explain 31B 1
python -m ngemma reproduce --seed 43
```

* **换配对规则。** 比较 E4B 和 31B，按层号和投影名配对只有 3/164 组吻合。按随机序列的全局序号配对，164/164 组吻合。这一步只用实测半径。
* **换 seed。** 仍然使用同一份实测半径，只把 seed 从 42 换成 43，落在区间内的投影组就只剩 12/967。
* **换一批张量。** 同一条序列还可以预测 BF16 的 Q/K 增益以及 26B 的路由和专家倍率。seed 42 对上了五款模型各自[从权重记录的增益摘要](ngemma/data/releases.json)，seed 43 一款也没对上。

[方法细节](docs/method.md)给出了每层的取数顺序、截断正态分布的公式、FP32 舍入路径和专家矩阵的变换方式。

## 在自己的权重上验证

nGemma 对五款 Base 的**文本权重**做等尺寸变换，保持原有模型结构、RMSNorm 的 ε 和生成配置。输入是原版 Hugging Face safetensors 目录。所有命令都能离线运行。

```bash
MODEL=/path/to/gemma-4-E2B
python -m ngemma inspect "$MODEL"
python -m tools.check_release "$MODEL"
```

`inspect` 只读取配置、分片文件头和增益向量。`check_release` 则逐张读取使用标量倍率的投影矩阵，重新计算半径并与仓库里的 CSV 比对。只想看几行权重时，可以直接读取。

```python
from ngemma import NGemma

m = NGemma("/path/to/gemma-4-E2B")
key = "layers.1.self_attn.o_proj.weight"
before = m.read(key, slice(0, 4))
after = m.tensor(key, slice(0, 4))
```

要保存完整的 nGemma 权重，请在源目录之外指定一个**尚不存在的目录**，并预留一份完整模型的磁盘空间。

```bash
python -m ngemma export "$MODEL" ./nGemma-E2B
```

导出保留原存储精度，未改动的张量逐字节复制。重新舍入、保留原始 ε 和恢复标称 Q/K 增益乘积都会影响 logits。微小变化也可能改变 top-k 专家选择。[支持的版本、精度和验证方法](docs/reproduce.md)

## 剩下的范数缺口来自哪里

[两条命令离线复现](analysis/averaging/README.zh-CN.md) 615 张稠密投影的末位计数与缺口关系，按层、模块和词频查看转角。[第二篇文章](https://zhitengli.github.io/blog/2026/gemma-4-averaging/zh/)解释了哪些结论依赖合并假设。

## 来源和许可

本项目独立分析 [Google DeepMind](https://huggingface.co/google) 公开发布的[五款模型](docs/reproduce.md#source-models)。博客的[相关章节](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/zh/#family)也介绍了 [qflen 在 Gemma 3 上的独立工作](https://github.com/qflen/gemma3-weight-forensics)。

原创代码采用 [Apache-2.0](LICENSE)。仓库不分发模型权重，各模型权重仍遵循上游条款。

引用时请使用 [Zhiteng Li, *nGemma: Recovering the Hyperball Geometry of Gemma 4* (2026)](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/#cite)。
