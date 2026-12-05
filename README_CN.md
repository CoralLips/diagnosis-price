# diagnosis_price

[English](README.md)

处理一次请求之前，要不要多花时间核对？如果第一次会出错，第二次核对值多少钱？这个 Python 库为校准好的二元诊断给出打平价格和分流比例，也能求解用户自定义的有限决策树。它把提问费用算入得分，选择在**最不利情形下与知情决策者差距最小**的策略。

## 安装与五行上手

使用 Python 3.10 或以上版本，运行时依赖 NumPy、SciPy。在源码目录执行 `python -m pip install .`，也可以安装随附的 wheel，执行 `python -m pip install release/diagnosis_price-0.1.0-py3-none-any.whl`。

```python
from diagnosis_price import recommend_diagnosis
policy = recommend_diagnosis(cost=.045, accuracy=.8, a=.4, b_rev=.24,
                             fallback_premium=.06, drift=.8, iid=True, max_questions=2)
print(policy.regime, f"{policy.purchase_fraction:.2%}")
print(f"{policy.k_low_two:.4f}", f"{policy.k_high:.4f}")
```

输出为 `sample_once 41.67%` 和 `0.0192 0.1800`。在看到本次答案以前，随机抽取 **5/12** 的请求各问一次，其余直接走保底。这个比例是抽取概率，小批次的实际人数会波动。

```sh
diagnosis-price --cost 0.045 --accuracy 0.8 --a 0.4 --b-rev 0.24 --fallback-premium 0.06 --drift 0.8 --iid --max-questions 2
python examples/warehouse_demo.py
python examples/updated_fallback.py
```

CLI 输出 JSON。先看 `regime` 对应的行动，再看 `scope` 和 `guarantee` 的适用范围、可证明的优势。价格正好打平返回 `price_tie`；缺少定价所需的观测返回 `needs_calibration`；负价格或非法次数会报错。输出附有中英文理由。

## 仓库的甲乙货架

师傅可能把两排货架名字叫反，新人也可能把名字听反，交货结果一时看不出问题。只纠正一端，在原班组有帮助，换班后又可能有害。示例设定两类故障、两种部署端点；一次核对的正确率为 80%；保底比随便修一端多得 0.06。这些数是算例设定，价格和结果必须换算成同一单位。

| 每次核对的成本 | 最多核对两次时的建议 |
|---|---|
| 0.010 | 随机抽取 5/12 各问两次。回答一致就修复，冲突就采用已标定收益的保底。 |
| 0.045 | 随机抽取 5/12 各问一次，据此修复。 |
| 0.200 | 全部直接保底。 |

![两问预算下的最优价格区间，右图放大了随错误相关收缩的低价区](assets/threshold_regions.png)

把两次误答的条件相关设为 0.8，第二次核对的打平价从 0.0192 降到 **0.00384**。每问收费 0.010 时，第二问的成本已经超过新增价值。相关性要在知道真实故障端的条件下测，用两个说话人回答有多像来代替会算错。

## 汽车库里的同一个数

目标 SQL 取加速指标的最小值。单换字段为气缸数、单把 MIN 换成 MAX、两处都换，连同原式，在 CoSQL 的 `car_1.sqlite` 实际数据行上分别得到 **8、3、24.8、8**。最后一个 8 来自另一字段和单位，光验数值会错过双重错误。若本机有该库，可只读执行：

```sh
python examples/warehouse_demo.py --database /path/to/car_1.sqlite
```

另一个可直接运行的对照汇总了 81 个 SQL 配置。没有残留错误、仅字段错、仅运算错、两者均错时，标量仍与目标相等的配置数依次为 **81、2、11、1**。设字段与运算都能可靠核实，暂缓答复值半分。有限决策树算得，当每问成本为 0.20 时两处都查，为 0.30 时暂缓，0.25 时两者同分。这里两次查的是两个不同未知量。程序随附汇总计数，原始数据库由原项目分发；这个收益对照不估算真人被追问后的因果效果。

![仓库与汽车数据库在不同成本下的最坏遗憾](assets/cost_regret_frontier.png)

两张图均为 300 dpi。可核对[生成图的数值表](assets/figure_values.json)与[绘图脚本](scripts/plot_release.py)。

## 闭式报价的边界

r = 2 × 核对正确率 − 1。相对于随机盲修，在两个可达部署端点的方向性修复优势为 +a 和 −b_rev；η 是固定保底相对盲修的额外收益。端点须满足 **0 < r < 1**、**a > b_rev > η > 0**、**0 < (a−b_rev)/(a+b_rev) < r**，并留有开中价区。若用零反转为校准中心，可输入漂移半径 Δ，此时须满足 **1/(1+r) < Δ < 1** 且 **b_rev = a(2Δ−1)**。其他中心可以直接给两个测到的端点，省略 `drift`。

| 计算对象 | 打平价或比例 |
|---|---|
| 一问与直接保底 | k₊ = ar − η |
| 条件独立时再问一次 | k₋ = η(1−r²)/2 |
| 两次误答条件相关为 ρ 时再问一次 | k₋⁽²⁾ = η(1−r²)(1−ρ)/2 |
| 中价区随机购买比例 | p = (a−b_rev)/[r(a+b_rev)]。零中心时等于 (1−Δ)/(rΔ)。 |

允许更深的独立追问时，低价只保证指定的双问策略胜过所有至多一问的策略；继续问还可能更好。三问及以上如有依赖，应补充联合答复分布。两两相关即使全部为零，也不足以给第三问定价。询问本身能改变人的能力、购买前已经得到免费线索、或新证据能改变保底的收益时，应按实际世界、时序、行动和收益建有限树。秒数要先换算成任务得分才能直接当价格。

## 自定义决策树

```python
from diagnosis_price import Probe, solve_matrix, solve_tree
rewards = [[1, 0, .55], [0, 1, .55]]  # 每行一个世界，每列一个终端行动
scan = Probe(cost=.03, channel=[[.8, .2], [.2, .8]])
blind = solve_matrix(rewards)
adapt = solve_tree(rewards, {"scan": scan}, max_queries=2)
print(blind.regret, adapt.regret, adapt.policy[()].queries)
```

固定的通道矩阵代表给定世界后每次重新独立抽答；`joint_channel` 可直接给相关答复的联合表。`binary_channel_from_correlations` 用条件误答率和相关矩阵构建一问或两问通道；更多次读数须提供联合错误张量。按历史返回通道的函数可描述自适应探针。`leaf_utilities` 可按已买证据更新终端行动收益，此时须给每个世界明确定义的知情参照收益。`min_queries` 可强制各策略使用同样预算。输出含最坏遗憾、各世界花费、终端行动概率和可达历史上的条件策略。树规模随深度增长，有限线性规划用 SciPy HiGHS 数值求解。

在[更新保底的示例](examples/updated_fallback.py)中，两次扫描冲突后，买到的新信息可以改变候选名单。在四货位的假设收益下，双方策略都花两问的钱，允许更新名单后最坏遗憾从 **0.339 降至 0.234**。

## 复现与引用

运行源码测试可执行 `python -m pip install -e ".[test]"` 和 `python -B -m pytest -q`。安装 `release` 可选依赖后，执行 `python -B scripts/plot_release.py` 重画两张图。[发布核验表](RELEASE_CHECK.md)提供离线构建、独立安装后的测试及校验值。

软件可引用 **Chengyi Liang，diagnosis_price 0.1.0**。对应研究论文：**Chengyi Liang，*The Price of Diagnosis*，v1.3（Paper 3），[https://doi.org/10.5281/zenodo.24850738](https://doi.org/10.5281/zenodo.24850738)**。配套三部曲与前置论文：*Alignment Without a Dictionary* v1.1（Paper 4，[10.5281/zenodo.24850818](https://doi.org/10.5281/zenodo.24850818)）、*When to Invent a Concept* v1.1（Paper 5，[10.5281/zenodo.24850828](https://doi.org/10.5281/zenodo.24850828)）及 Paper 1（[10.5281/zenodo.24460714](https://doi.org/10.5281/zenodo.24460714)）。软件与随附示例采用 [MIT 许可](LICENSE)。
