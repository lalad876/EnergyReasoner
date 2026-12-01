# 微电网环境（V1.0）

本包实现 EnergyReasoner 实验的仿真器部分。它是一个纯仿真器：接收真实外生数据和电池动作，返回成本、奖励和诊断信息。它**不**包含预测模型或 LLM 策略。策略包装层必须用预测值构造模型输入，而环境只能使用实际值（actuals）。明确这个边界，是为了避免把预测误差混入策略评分。

## 单位与符号约定

- 功率：kW；能量：kWh；时间：每小时一行数据；价格：EUR/kWh。
- 电池功率为正表示充电，为负表示放电。
- 电网功率为正表示进口（购电），为负表示出口（上网）。
- 功率平衡：`P_grid = P_load + P_battery - P_PV - P_wind - P_curtailed`。

电池动态：

```
E_{t+1} = E_t + eta_charge * P_charge * dt
                - P_discharge / eta_discharge * dt
SOC = E / capacity
```

V1.0 冻结的 BESS 参数：200 kW / 800 kWh，SOC 0.10–0.90，eta_c = eta_d = 0.90。

## 文件说明

| 文件 | 作用 |
|---|---|
| `config.py` | `BatteryConfig`、`RewardConfig`（含退化成本）、`ScenarioConfig`；JSON 读写 |
| `battery.py` | 电池状态、可行功率边界、动作投影、单步物理 |
| `microgrid.py` | `ScenarioArrays`、`MicrogridEnv`、`StepResult`、`EpisodeResult` |
| `data.py` | OPSD 原始数据映射、价格拼接、场景卡、离线无效小时填补 |
| `baselines.py` | 用于冒烟测试/基线的简单自消纳规则 |
| `tariffs.py` | 可配置分时电价（TOU）转换 |
| `dp.py` | 完美预见 DP 基线；原电价/分时电价对比 CLI |
| `selftest.py` | 无第三方依赖的 assert 自测 |
| `../forecasting/policy_interface.py` | 24 小时预测 → 6 动作策略接口；含 Seasonal Naive forecast provider |
| `../forecasting/forecast_v0.py` | 预测 v0：Seasonal Naive + 训练期残差分位带；评估与校准 |
| `../forecasting/selftest.py` | 预测-策略接口和 forecast v0 自测 |
| `../training/dp_labels.py` | 预测约束滚动 DP 标签生成器；输出 SFT JSONL |
| `../training/format_sft.py` | 标签转 tokenizer 无关的 system/user/assistant chat JSONL |
| `../training/sft_data.py` | Qwen chat template、completion-only label mask、token 统计 |
| `../training/sft_train.py` | Qwen LoRA-SFT 入口（transformers Trainer + PEFT） |
| `../training/eval_sft.py` | SFT 贪心生成与 JSON/动作解析评估 |
| `../training/selftest.py` | 标签和 SFT 格式自测 |
| `../training/selftest_sft.py` | tokenizer 和 label mask 自测 |
| `../evaluation/rolling_baselines.py` | 无储能/阈值/预测 DP/完美预见 DP 的统一对照 |
| `../configs/scenario.json` | 原电价（wholesale）对照场景参数 |
| `../configs/scenario_tou.json` | V1.0 训练/评估场景：TOU v1 |
| `../configs/tariff_tou.json` | 默认 TOU 测试费率 |

## 快速开始

运行自测：

```bash
.venv/Scripts/python.exe -m environment.selftest
```

加载真实数据，打印并保存原电价对照场景卡：

```bash
.venv/Scripts/python.exe -m environment.data
```

运行完美预见 DP 基线（原电价 + 分时电价）：

```bash
.venv/Scripts/python.exe -m environment.dp
```

默认运行 2019 全年，输出 `results/dp_baseline.json` 和 `results/dp_dispatch/dp_dispatch_*.csv`。可用 `--start/--end` 改变时间窗，用 `--degradation-cost` 覆盖场景中的退化成本，用 `--no-dispatch` 跳过逐小时 CSV。也可以传 `--config configs/scenario_tou.json`；CLI 会先从该配置的 TOU 价格还原出原电价基础场景，再分别生成 `wholesale` 和 `tou` 两组结果，不会把两组都变成 TOU。

训练/评估统一使用 **TOU v1**：`configs/scenario_tou.json`（价格模式 `tou`，费率文件 `configs/tariff_tou.json`）。`configs/scenario.json` 保留为原电价对照，不再作为训练主场景。不传 `config` 调用 `load_scenario()` 时默认读取 TOU 训练配置；需要原电价时必须显式传入 `configs/scenario.json`。

运行一个 6 小时动作块：

```python
from environment import MicrogridEnv, ScenarioConfig
from environment.data import load_scenario

cfg = ScenarioConfig.from_json("configs/scenario_tou.json")
scenario = load_scenario(config=cfg)  # 已应用 TOU v1 价格
env = MicrogridEnv(scenario, cfg, start_idx=0, initial_soc=0.5)
result = env.run([0, 50, 100, 0, -50, -100])
print(result.summary())
```

环境本身不强制 LLM 的动作数量契约。它支持 6 个动作（6 小时块）、24 个动作（一天）或全年。V1.0 的训练/评估契约为每次调用输入 24 小时预测、输出并执行 6 个动作，然后滚动重新规划。TOU 价格是已知的日周期表，因此价格预测可以是精确的计划值；风光和负荷预测仍按当时可获得的信息构造。

## 预测到策略接口

`forecasting/policy_interface.py` 是预测层和微电网环境之间的边界：

- `ForecastWindow`：未来 24 小时 PV、风电、负荷和购/售电价预测；
- `PolicyObservation`：策略可见的完整信息集，只含预测值、当前 SOC 和设备参数，不含未来实际值；
- `run_rolling_policy()`：每 6 小时构造一次观测，接收 6 个归一化动作，在环境中连续执行，再进入下一个 6 小时块；
- `SeasonalNaiveForecaster`：接口 smoke test 用的 park 级季节性朴素预测，只使用 origin 之前 24 小时的实际值。

运行预测策略接口自测和示例：

```bash
.venv/Scripts/python.exe -m forecasting.selftest
.venv/Scripts/python.exe -m forecasting.policy_interface --blocks 4 \
  --save-observation results/forecasting/example_policy_observation.json

# forecast v0：在 2015-03..2017 拟合残差分位带，在 2018 评估
.venv/Scripts/python.exe -m forecasting.forecast_v0 \
  --start 2018-01-01 --end 2019-01-01

# 生成 train/val/test 的预测约束 DP 标签
.venv/Scripts/python.exe -m training.dp_labels --split all

# 转成 tokenizer 无关的 Qwen chat messages
.venv/Scripts/python.exe -m training.format_sft --split all

# Qwen chat template、token 长度和 completion-only label mask
.venv/Scripts/python.exe -m training.sft_data
.venv/Scripts/python.exe -m training.selftest_sft

# CPU 单步 LoRA smoke test
.venv/Scripts/python.exe -m training.sft_train \
  --max-train-samples 2 --max-eval-samples 2 \
  --subset-mode first --max-steps 1 --eval-steps 1 \
  --output-dir results/sft/one_step

# 无储能/阈值/预测 DP/完美预见 DP 统一对照
.venv/Scripts/python.exe -m evaluation.rolling_baselines --split both
```

示例使用一个简单的 TOU 阈值规则策略，仅用于验证接口，不是正式基线。`forecasting/seasonal_naive.py` 仍是早期全国尺度概率预测原型，尚未接入 park 级接口；park 级接口的预测 v0 见下一节。

## 预测 v0

`forecasting/forecast_v0.py` 把 park 级预测固定为可复现的 v0：

- p50：同一小时前 24 小时的实际值（Seasonal Naive，lag 24）；
- 预测起点：每 6 小时；
- 预测范围：未来 24 小时；
- p10/p90：用 2015-03 至 2017 年底的滚动残差分位数标定；
- 只使用 origin 之前的历史实际值构造预测；未来实际值只用于离线评分；
- TOU 价格是确定的日周期表，因此价格直接取计划值；风光和负荷不读取未来实际值。

2018 年评估结果（`results/forecasting/forecast_v0_metrics.json`）：

| 目标 | MAE | RMSE | PICP80 | MPIW80 |
|---|---:|---:|---:|---:|
| PV | 9.15 kW | 19.97 kW | 0.828 | 26.53 kW |
| 风电 | 27.66 kW | 38.20 kW | 0.801 | 78.63 kW |
| 负荷 | 29.75 kW | 45.29 kW | 0.790 | 109.04 kW |

样本数为 2018 年 1,457 个有效 6 小时起点。这个 v0 不是训练好的大型预测模型，也没有使用数值天气预报；它的作用是先冻结一个透明、无泄漏的预测层，让策略和标签接口可以独立推进。预测误差是当前场景的已知上游误差，不应把预测质量算作策略能力。

## 预测约束 DP 标签

`training/dp_labels.py` 生成 SFT 用的动作标签。每个 6 小时块：

1. 从 forecast v0 取得未来 24 小时 pv/wind/load 和已知 TOU 价格；
2. 在**预测窗口**上求解 DP，终端储能按该窗口平均购电价估值；
3. 取 DP 的前 6 个归一化动作作为标签；
4. 在仿真器中使用未来实际值执行这 6 个动作，记录真实成本和约束事件。

模型 prompt 只包含预测值、当前 SOC 和设备参数；真实成本、真实风光/负荷只出现在 `metadata` 中，不进入 prompt。这里使用的是预测约束 DP，不是 `environment/dp.py` 的完美预见 DP；后者只作为上界和对照。

当前生成结果（`dataset/dp_labels_summary.json`）：

| split | 时间范围 | 块数 | 有效块 | 违约块 | 请求吞吐等效循环 |
|---|---:|---:|---:|---:|---:|
| train | 2015-01-02–2017-12-31 | 4,328 | 4,328 | 0 | 1,885.9 |
| val | 2018 | 1,457 | 1,457 | 0 | 637.6 |
| test | 2019-01-01–2019-12-29 | 1,452 | 1,452 | 0 | 634.8 |

生成命令：

```bash
.venv/Scripts/python.exe -m training.dp_labels --split all
```

输出为 `dataset/sft_train.jsonl`、`dataset/sft_val.jsonl`、`dataset/sft_test.jsonl`。每条记录包含 `prompt`、`completion`（6 个归一化动作）和 `metadata`（实际执行成本、SOC、约束事件等）。`training/format_sft.py` 再把它们转成 `dataset/qwen_*.jsonl`，每条含 `system`/`user`/`assistant` 三条消息，可直接调用 Qwen 的 `apply_chat_template`。无效小时不会被填补；预测或执行窗口遇到无效小时时停止当前 episode，并从下一个可用 origin 继续。

## 奖励

环境奖励为：

```
reward = -(grid_cost
           + curtailment_penalty
           + violation_penalty
           + unserved_load_penalty
           + degradation_cost)
```

- `grid_cost` 使用分开的购电价格和售电价格。
- `curtailment_penalty` 作用于因达到出口上限而弃掉的可再生能源。
- `violation_penalty` 作用于因 SOC、额定功率或进口上限投影而被裁剪的请求功率。裁剪量会被记录，不会静默丢弃。
- `unserved_load_penalty` 作用于进口上限内无法满足的负荷。
- `degradation_cost = (charge_kwh + discharge_kwh) * degradation_cost_eur_per_kwh`，按实际电池吞吐计费；V1.0 场景取 0.015 EUR/kWh。

终端储能价值 `V(SOC_{t+6})` **不在**环境中。它属于滚动时域 RL 包装层或 DP 标签生成器，因此同一环境可用于 SFT 标签、基线和 GRPO。

## 场景卡结果（当前占位数据）

原电价对照场景卡保存在 `results/scenario_card.json`。在将全国负荷缩放到 500 kW、PV 400 kWp、风电 200 kW 的情况下：

- 年负荷 3,154.7 MWh；可再生占比 25.5%；
- PV 峰值 274.9 kW（逆变器利用率 0.764；逆变器限发 0 小时）；
- 风电峰值 200 kW（额定利用率 1.0；截断前 profile > 1 共 54 小时）；
- 无储能最大进口 476.4 kW，上限 700 kW（利用率 0.681）；
- 无储能最大余电 43.1 kW，出口上限 300 kW（利用率 0.144）；
- 弃电小时数为 0，出口受限小时数为 0；
- 未计退化的单次日循环毛估计约 0.06 kEUR/年（日内口径，约 0.02% 的无储能成本，不是 DP 结果）；2019 年完美预见 DP 基线（`environment/dp.py`）在计入 0.015 EUR/kWh 退化成本后，电池净价值约 0.5 kEUR/年（0.14%，主要利用跨日/跨季价差）。

结论：在该基础场景中，SOC/额定功率约束会起作用，但并网进口/出口约束实际上不生效。能量管理空间主要来自跨日/多日的购电平移，而不是每天满循环的日内套利。如果实验要研究并网约束推理或弃电，需要增加压力场景（更高可再生渗透、更低出口上限，或夜间低谷更深的工业负荷）。全国负荷形状目前只是占位；工业负荷曲线仍需冻结。

## DP 基线：原电价 vs 分时电价

`environment/dp.py` 把完美预见 DP 固化为可复用基线。它使用与 `MicrogridEnv` 相同的电池模型、功率平衡、弃电、未供负荷和吞吐退化成本：81 个 SOC 网格点、9 档归一化动作、逐小时；退化成本按 `(充电量 + 放电量) * degradation_cost_eur_per_kwh` 计入目标。终端储能按 horizon 平均购电价估值，DP 净成本 = 运行成本（含退化） - 终端储能价值，电池净价值 = 无储能成本 - DP 净成本；退化前毛价值 = 净价值 + 退化成本（同一策略）。2019 年 25 个无效小时用线性插值填补；这只用于离线基线，**不要**用来构造策略观测。

下面的代码保留手动转换，是为了并排展示同一基础序列上的原电价与 TOU；训练时直接加载 `configs/scenario_tou.json` 即可由 `load_scenario` 自动应用 TOU。

```python
from environment import ScenarioConfig, run_dp_baseline, slice_by_time
from environment.data import fill_invalid_hours, load_scenario
from environment.tariffs import TouTariff, apply_tou_tariff

cfg = ScenarioConfig.from_json("configs/scenario.json")
base = fill_invalid_hours(
    slice_by_time(
        load_scenario(config=cfg),
        "2019-01-01 00:00:00",
        "2020-01-01 00:00:00",
    )
)
tou = apply_tou_tariff(base, TouTariff.from_json("configs/tariff_tou.json"))

for label, scenario in (("wholesale", base), ("tou", tou)):
    result = run_dp_baseline(scenario, cfg, label=label)
    print(result.summary())
```

2019 全年结果：

| 指标 | 原电价（wholesale） | 分时电价（TOU v1） |
|---|---:|---:|
| 无储能成本（kEUR/年） | 334.43 | 377.01 |
| DP 净成本（kEUR/年） | 333.97 | 351.70 |
| 退化前毛价值（同一策略，kEUR/年） | 0.93 | 37.58 |
| 退化成本（kEUR/年） | 0.47 | 12.26 |
| 电池净价值（kEUR/年） | 0.46 | 25.31 |
| 净价值 / 无储能成本 | 0.14% | 6.71% |
| 等效满循环（次/年） | 21.6 | 571.6 |
| 吞吐量（MWh/年） | 31.3 | 817.6 |
| 充电 / 放电（MWh/年） | 17.45 / 13.85 | 451.75 / 365.85 |
| 充电均价 / 放电时购电价（EUR/kWh） | 0.0814 / 0.1667 | 0.1111 / 0.2399 |
| 期末 SOC | 0.895 | 0.594 |

两组违约成本、弃电和未供负荷均约为 0；期末储能价值分别为 43.5 EUR 和 11.8 EUR。DP 自身预测净成本与通过环境执行的净成本有少量差异（原电价约 2 EUR，TOU 约 43 EUR），来自 SOC 网格插值和动作平局时的零动作偏好；表中使用执行后的环境成本。`degradation_cost_eur_per_kwh` 默认为 0.015，可通过 `--degradation-cost` 覆盖。

退化成本敏感性（每次运行都会重新优化；括号内为净价值占无储能成本的比例）：

| 退化成本（EUR/kWh 吞吐） | 原电价净价值（kEUR/年） | TOU v1 净价值（kEUR/年） |
|---|---:|---:|
| 0.010 | 0.64（0.19%） | 29.16（7.73%） |
| 0.015 | 0.46（0.14%） | 25.31（6.71%） |
| 0.020 | 0.34（0.10%） | 21.23（5.63%） |

0.01 和 0.02 的汇总保存在 `results/dp_sensitivity_deg001.json` 和 `results/dp_sensitivity_deg002.json`。

### 原电价：空间很小，退化后更小

原电价下电池净价值 0.46 kEUR/年（0.14%），退化前毛价值 0.93 kEUR/年，退化成本 0.47 kEUR/年。DP 只做约 21.6 次等效满循环/年（约 0.06 次/天）、31.3 MWh 吞吐，说明它主动减少吞吐以避开退化成本；此前未计退化的 1.31 kEUR/年不能直接与当前净价值比较，因为策略已经改变。收益主要来自跨日/跨季购电平移，不是每天满循环的日内套利；之前的单次日循环估计只有约 0.06 kEUR/年。若退化成本高于当前假设，原电价的电池净价值可能归零。

### 分时电价：计入退化后仍有明显空间

TOU v1 的电池净价值为 25.31 kEUR/年（6.71%）：退化前毛价值 37.58 kEUR/年（9.97%），退化成本 12.26 kEUR/年。优化后的策略约 571.6 次等效满循环/年（约 1.57 次/天）、817.6 MWh/年吞吐；平均充电购电价 0.1111 EUR/kWh，放电时段平均购电价 0.2399 EUR/kWh。收益来自谷时充电、峰时放电避免购电。

相比未计退化时的 38.05 kEUR/年（10.09%），退化成本直接减少 12.26 kEUR/年，且 DP 会降低吞吐；净空间仍有 6.71%。但 571.6 次/年对电池寿命假设偏激进，且 0.015 EUR/kWh 只是线性退化假设的中值；0.01–0.02 的敏感性见上表，TOU 净价值仍为 21.2–29.2 kEUR/年。该成本按充电 + 放电吞吐计，不是电化学循环寿命模型。

TOU 配置在 `configs/tariff_tou.json`：`Europe/Berlin` 时区，售电 0.05 EUR/kWh；谷时 23–07 为 0.08，平时 07–10、15–18、21–23 为 0.15，峰时 10–15、18–21 为 0.24。它是用于验证场景设计空间的**测试费率**，不是对真实德国工业电价的声明；可以直接改这个 JSON 跑其他费率。

### 滚动策略基线（可部署 vs 上界）

`evaluation/rolling_baselines.py` 在同一段实际时间、同一初始 SOC、同一终端电价
口径下比较：

- `no_storage`：电池全程零动作；
- `forecast_threshold`：用 24 小时预测中的购电价做谷充峰放规则；
- `forecast_constrained_dp`：SFT 标签来源，只在 24 小时预测窗口上求解 DP，执行
  前 6 小时并滚动；
- `perfect_foresight_dp`：完美预见 DP，只作为不可部署上界。

结果（终端储能按评估期实际购电价均值估值；价值 = 无储能净成本 − 策略净成本）：

| split | 策略 | 执行小时 | 净成本（kEUR） | 电池价值（kEUR） | 价值占比 | 等效循环 |
|---|---|---:|---:|---:|---:|---:|
| 2018 val | 无储能 | 8,742 | 381.91 | 0.00 | 0.00% | 0.0 |
| 2018 val | 预测阈值 | 8,742 | 364.46 | 17.45 | 4.57% | 260.0 |
| 2018 val | 预测约束 DP | 8,742 | 358.12 | 23.79 | 6.23% | 570.5 |
| 2018 val | 完美预见 DP | 8,742 | 356.64 | 25.28 | 6.62% | 569.8 |
| 2019 test | 无储能 | 8,712 | 375.51 | 0.00 | 0.00% | 0.0 |
| 2019 test | 预测阈值 | 8,712 | 358.06 | 17.45 | 4.65% | 259.3 |
| 2019 test | 预测约束 DP | 8,712 | 351.80 | 23.71 | 6.31% | 568.2 |
| 2019 test | 完美预见 DP | 8,712 | 350.33 | 25.18 | 6.70% | 568.5 |

预测约束 DP 已拿到完美预见上界约 94% 的电池价值，说明当前 v0 预测误差不是
主要瓶颈；但两者都约 568–570 次等效满循环/年，明显高于原电价 DP 的 21.6
次/年，循环寿命/退化模型假设仍需单独检查。完整结果在
`results/evaluation/rolling_baselines.json`。

两组结果都表明当前基础场景的并网约束没有生效：无弃电、无未供负荷，出口电量相对于进口可忽略。因此 DP 的收益主要是购电时移，而不是并网约束推理或弃电管理。

如果希望 LLM 学习并网约束、弃电或峰荷管理，建议至少加入以下一项：

- 需量电费/容量电费（峰荷削减，通常最有效）；
- 更高可再生渗透 + 更低出口上限（制造弃电和自消纳）；
- 更低的进口上限或更高的负荷峰值（让并网约束真正生效）；
- 夜间低谷更深的工业负荷曲线。

DP 基线本身是完美预见上界，不是可部署策略，也不是 SFT 标签；基于预测的 6 小时滚动策略会低于这些数值。

## 已知限制

- 电池退化用线性吞吐成本近似，已纳入环境奖励和 DP 目标；未建模完整电化学/循环寿命模型、热效应、日历老化，以及倍率/深度对退化的影响。
- 弃电只由出口上限触发，不由负电价触发；策略可以通过充电避免负电价出口，但不能显式选择弃电。弃电惩罚是固定的 EUR/kWh，不是损失收入；PV/风电弃电量按比例分配用于诊断。
- 退化成本按实际吞吐收取；吞吐量记录在 `StepResult` 和 `EpisodeResult` 中，可在 RL 包装层另外加入循环次数约束。
- `baselines.py` 中的规则基线使用实际值（完美信息冒烟测试）。基于预测的规则应把预测值传给控制器。
- DP 基线是完美预见上界，不是可部署策略，也不是基于预测的 SFT 标签。`solve_dp` 使用 81 点 SOC 网格和线性插值，因此 DP 预测净成本与环境执行净成本可能有少量差异；终端储能按 horizon 平均购电价估值，改变时间窗会改变终端假设。
- `fill_invalid_hours` 只用于离线 DP 分析。2019 年有 25 个无效小时被填补；在线策略的观测不应使用这些填补值。
- TOU v1 是测试费率，不是实际工业电价；TOU 结果依赖这个费率设置，不代表真实市场收益。
- 场景卡中的单次日循环估计不是 DP 结果；DP 基线见「DP 基线：原电价 vs 分时电价」。

## 下一步

1. 训练场景已选定 TOU v1，并固化在 `configs/scenario_tou.json`：0.015 EUR/kWh 退化成本下仍有 6.71% 的净空间（0.01–0.02 的敏感性已在上表）。仍需冻结负荷曲线，并确认测试费率、退化成本基准和循环约束/需量电费是否作为后续压力场景，而不是重新在 wholesale 与 TOU 之间做场景选择。
2. 预测→策略接口 v0 和 park 级 forecast v0 已建立：`forecasting/policy_interface.py` 固定 24 小时预测输入和 6 动作滚动契约，`forecasting/forecast_v0.py` 固定 Seasonal Naive + 残差分位带并给出 2018 年误差指标。后续可以在不改变接口的前提下替换为更强的预测模型。
3. 预测约束滚动 DP 标签生成器已建立：`training/dp_labels.py` 只使用模型可见的预测窗口求解 DP，并把 6 小时动作执行到实际环境；当前完美预见 DP 仅作为上界，未进入标签。
4. SFT 数据与 Qwen tokenizer 已对齐：`training/sft_data.py` 套用 Qwen chat template，prompt 全部 mask，只在 assistant JSON + `<|im_end|>` 上计算 loss；全量样本最大 1,003 token，`max_length=1024` 无截断。Qwen2.5-0.5B-Instruct 的 CPU smoke test 已把生成 JSON 解析率从基座的 0 提升到 1.0，4 条样本过拟合后 exact match 也达到 1.0；但 held-out 动作仍未泛化，且本机无 GPU，0.5B 只验证管线，不构成正式 SFT 结果。
5. 滚动基线已建立：`evaluation/rolling_baselines.py` 在同一时间窗比较无储能、预测阈值、预测约束 DP 和完美预见 DP；预测约束 DP 已达到完美预见上界约 94% 的电池价值。
6. 仍需处理：GPU 上的正式 Qwen SFT、RFT 对照、GRPO 奖励尺度/末端 SOC 效应、工业负荷曲线冻结、预测模型升级，以及更接近真实并网约束的压力场景。
