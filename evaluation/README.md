# 策略评估

## 滚动基线

`rolling_baselines.py` 在同一实际时间窗、同一初始 SOC、同一终端电价口径下比较：

| 策略 | 可见信息 | 用途 |
|---|---|---|
| `no_storage` | 无 | 无电池参照 |
| `forecast_threshold` | 24 小时预测购电价 | 透明规则基线 |
| `forecast_constrained_dp` | 24 小时预测窗口 | SFT 标签来源、可部署参照 |
| `perfect_foresight_dp` | 未来实际值 | 不可部署上界 |

```bash
.venv/Scripts/python.exe -m evaluation.rolling_baselines --split both
```

输出 `results/evaluation/rolling_baselines.json`。当前结果：

| split | 策略 | 净成本（kEUR） | 电池价值（kEUR） | 价值占比 |
|---|---|---:|---:|---:|
| 2018 val | 无储能 | 381.91 | 0.00 | 0.00% |
| 2018 val | 预测阈值 | 364.46 | 17.45 | 4.57% |
| 2018 val | 预测约束 DP | 358.12 | 23.79 | 6.23% |
| 2018 val | 完美预见 DP | 356.64 | 25.28 | 6.62% |
| 2019 test | 无储能 | 375.51 | 0.00 | 0.00% |
| 2019 test | 预测阈值 | 358.06 | 17.45 | 4.65% |
| 2019 test | 预测约束 DP | 351.80 | 23.71 | 6.31% |
| 2019 test | 完美预见 DP | 350.33 | 25.18 | 6.70% |

预测约束 DP 已达到完美预见上界约 94% 的电池价值。后续 SFT、RFT、GRPO 的策略
应在相同 split 和相同滚动执行规则下与这四行比较，不能只报告训练 loss。

## 尚缺

- SFT/RFT/GRPO 模型的实际仿真经济性评估；
- 循环约束、需量电费、并网压力场景；
- 多种子/多时间窗的置信区间；
- 与 RFT 的计算量匹配说明。
