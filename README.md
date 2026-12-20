# SidTrail · 语义编码能否改善下一件商品的推荐？

比较热门、一阶转移、全目录注意力分类、语义编码和随机置换编码。两组生成式模型使用相同的编码树、训练顺序和解码预算。可逐层检查目标是在何时被剪掉的。

**5 轮真实交易回测**中，语义编码的长尾 Recall@20 为 12.30%，随机置换编码为 11.20%，普通注意力分类为 12.69%。语义编码优于置换对照，但没超过全目录分类。合成环境中的优势更大。

这里用 [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) 评估下一购物篮的代表商品，结果只代表筛选后的 256 件商品。详见[数据处理与复现](sidtrail/README.md)。

![真实零售数据上各模型的长尾 Recall@20](sidtrail/results/retail.svg)

[实验设计与输入格式](sidtrail/README.md) · [逐种子结果](sidtrail/results/retail.json) · [测试](sidtrail/tests/)

## 快速开始

使用 Python 3.10 或更高版本。在仓库根目录运行以下命令，默认采用合成数据。

```bash
cd sidtrail
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests
python -B run.py --seed 42 --output result.json
python -B benchmark.py --check
```

真实数据回测需另行准备 UCI 文件。转换后在同一目录运行 `python -B benchmark.py --retail retail --check`。

## 原有命令行工具

以下工具保留原接口，请从仓库根目录运行。

## synthetic_data_quality_budgeted_eval

（搜索推荐广告场景）当合成数据的质量分水岭出现提示词变化时，结论还站得住吗？用口径一致性比对界定可接受的偏差范围。

### 要回答的问题

- 子问题：合成数据的质量分水岭
- 提问角度：boundary
- 测量方式：口径一致性比对（指标字段 `consistency_rate`，单位 比例）
- 实验协议：预算内评测 —— 在给定预算内挑选评测样本，报告预算消耗与覆盖程度
- 重点排查的失败模式：提示词变化

### 快速开始

仅依赖 Python 标准库。

```bash
python synthetic_data_quality_budgeted_eval.py --help
python synthetic_data_quality_budgeted_eval.py --input sample.txt
python synthetic_data_quality_budgeted_eval.py --input sample.txt --json
```

输入文件按行解析。协议「预算内评测」使用分隔符 `,` 区分标签与载荷。

### 用法

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--input` | 输入文件路径 | 无（必填） |
| `--limit` | 只处理前 N 行 | 0 表示不限 |
| `--json` | 以 JSON 输出结果 | 关闭 |
| `--threshold` | 判定阈值 | 0 |
| `--budget` | 预算条数 | 50 |
| `--bins` | 分桶数量 | 10 |
| `--components` | 组件列表（逗号分隔） | 无 |

### 输出

```text
读取 1 个文件，共 3 条记录
处理完成，耗时 0.002s
```

### 判定规则

同一事实在不同表述间的一致率低于 95% 即判定口径不一致。

报告冲突事实对，便于定位分歧来源。

### 复现步骤

1. 按上面的分隔符准备输入文件，每行一条样本；
2. 运行 `python synthetic_data_quality_budgeted_eval.py --input sample.txt --json`；
3. 记录运行环境、输入文件与完整输出；
4. **未运行的指标不要引用**：本仓库只提供测量方法与判定规则，
   不预填任何实测数字。填入实测值前请确认对应命令与输入一致。

### 适用与不适用

- 适用：需要可脚本化、可离线复核的「合成数据的质量分水岭」测量。
- 不适用：需要真实线上流量回放或分布式压测的场景。

### 与同类方案的区别

同类脚本通常只输出一个总数，无法回答「哪一段出的问题」。
这个实现把 consistency_rate 拆成可核对的分量，并明确给出判定规则与反例，
让人能追问结论是怎么来的，而不是接受一个无法追问来源的数字。

### 来源与参考

- Python 官方文档 argparse：<https://docs.python.org/3/library/argparse.html>
- Python 官方文档 statistics：<https://docs.python.org/3/library/statistics.html>
