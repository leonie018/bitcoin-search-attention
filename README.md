# 地缘政治风险能帮助预测比特币搜索热度吗？

**Python 与数据分析课程项目** · 58 个国家和地区 · 2015—2025 年 · 6,960 条地区月度预测

[查看完整 Jupyter 分析](notebooks/attention.ipynb) · [运行脚本](attention.py) · [数据说明](data/README.md) · [测试结果](reports/tables/scores.csv)

每月末，判断下个月当地的比特币搜索指数是否会超过过去 12 个月的第 75 百分位数。这种定义让每个地区与自己的历史比较。已知搜索趋势和全球 BTC 行情之后，当地的地缘政治风险指数（GPR）还能带来多少额外信息？

## 测试结果

在 2024—2025 年的 1,392 条预测中，**只用搜索和行情的模型 A 平均误差最低**。加入 GPR 后，24 个月有 13 个月出现改善，但其余月份的损失抵消了这些改善。整体 Brier 分数上升约 0.000089，未观察到稳定的额外预测价值。

| 方案 | 输入 | Brier ↓ | ROC-AUC ↑ |
|---|---|---:|---:|
| M0　历史比例 | 按当月是否高关注分组 | 0.175875 | 0.7203 |
| A　逻辑回归 | 当月状态、距门槛的差距、搜索变化、BTC 收益和波动率 | **0.160552** | **0.7912** |
| B　逻辑回归 | A 的全部输入，另加上月 GPR 水平与变化 | 0.160641 | 0.7869 |

![逐月比较 A 与 B 的概率预测误差](reports/figures/gain.png)

每根柱代表一个目标月。柱高为两组平均平方误差之差（A 减 B）乘以 10,000，正值表示增加风险指标后更准。2024 年 7 月的退步幅度约为 2025 年 1 月改善幅度的两倍。

[分组结果](reports/tables/states.csv)显示，当月已处于高关注状态时，增加风险信息略有帮助。但在其余 1,008 条记录中，误差反而上升。[排除训练期零值比例超过一半的地区](reports/tables/sensitivity.csv)后，总体方向相同。

## 本地运行

建议使用 Python 3.11—3.13。已用 Python 3.13.9 运行。在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python attention.py --demo
python -m unittest discover -s tests -v
```

模拟模式固定随机种子，构造 8 个有效虚拟地区，在 `demo_output/` 单独生成图表。**模拟数据用于检查代码流程，不会复现上表数值。** 中文图表需要微软雅黑、黑体、苹方或 Noto Sans CJK SC 等字体。

若持有两份[原始文件](data/README.md)，可重新生成 `reports/` 里的三张图和五份汇总表。

```bash
python attention.py
# 也可以指定包含 gpr 和 daily 两个子文件夹的目录
python attention.py --raw "path/to/raw"
```

在已有 Jupyter 的环境可直接打开 [attention.ipynb](notebooks/attention.ipynb)。如需安装交互环境，可运行以下命令。

```bash
python -m pip install jupyterlab
python -m jupyterlab notebooks/attention.ipynb
```

Notebook 自带分步代码与归档输出。没有原始数据时，将首个代码单元中的 `DEMO = False` 改为 `True`，再依次运行全部单元。建议在副本中运行演示，以保留真实结果。

## 研究设计

1. **确定门槛。** 预测月末以截至当月的 12 个搜索指数计算上四分位数。下月指数严格超过该数值时记为 1。[查看美国示例](reports/figures/history.png)
2. **按目标月划分。** 2016—2021 年训练，2022—2023 年验证。固定输入与参数之后，用训练及验证期重估模型，在 2024—2025 年检验。所有地区同期进入同一组。[查看筛选过程](reports/tables/sample.csv)
3. **对照评价。** [基准组](reports/figures/states.png)用拟合期分组比例。A 与 B 均用拟合期标准化和相同的逻辑回归设置。主指标 Brier 是概率与 0/1 标签之间的平均平方误差，ROC-AUC 衡量排序能力。[查看逐月结果](reports/tables/months.csv)

同月各地区共享行情，测试期仅覆盖 24 个不同月份。归档资料未保留每次发布和修订时间，GPR 滞后一个月属于近似处理。结论限于历史预测表现，不能据此推断因果关系、资金流向或交易意愿。

代码沿用仓库的 [MIT 许可](LICENSE)。原始数据的使用与再分发须遵循各自来源的规定。
