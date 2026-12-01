# 训练数据与 Qwen SFT

## 当前状态

已完成：

- 预测约束滚动 DP 标签；
- tokenizer 无关的 chat JSONL；
- Qwen2.5 chat template 对齐；
- completion-only label mask；
- 全量 token 长度检查（无截断）；
- LoRA-SFT 和贪心生成评估脚本；
- CPU 单步/小样本 smoke test。

未完成：

- 正式规模 LoRA-SFT（本机只有 CPU，不适合 0.5B 以上的完整训练）；
- SFT 模型的经济性评估；
- RFT / rejection sampling 对照；
- GRPO 仿真反馈训练。

## 脚本

| 脚本 | 作用 |
|---|---|
| `dp_labels.py` | 用 forecast v0 的 24 小时预测窗口求解滚动 DP，执行 6 小时并生成标签 |
| `format_sft.py` | 原始标签 → `system`/`user`/`assistant` chat JSONL；user 观测做无损决策级压缩 |
| `sft_data.py` | Qwen chat template、completion-only labels、token 统计和 SFT Dataset |
| `sft_train.py` | LoRA-SFT（transformers `Trainer` + PEFT） |
| `eval_sft.py` | 贪心生成、JSON 解析率、动作 exact match / position accuracy / MAE |
| `selftest.py` | 标签、动作网格、信息隔离和 chat 格式自测 |
| `selftest_sft.py` | tokenizer、chat template、label mask、padding 自测 |

## 依赖与模型

```bash
uv pip install --python .venv/Scripts/python.exe -r requirements-training.txt
```

已锁定：`torch 2.15.0`、`transformers 4.51.3`、`peft 0.15.2`、
`trl 0.17.0`、`datasets 3.6.0`、`accelerate 1.7.0`。本机是
`torch 2.15.0+cpu`，无 CUDA GPU，16 GB RAM。

本地 smoke-test 模型：`models/Qwen2.5-0.5B-Instruct`（Apache-2.0，约 943 MB）。
它只用于验证管线和格式学习，不是最终策略模型。正式实验应换更大的 Qwen
checkpoint 并在 GPU 上训练。

## 命令

```bash
# 1. 原始标签 → chat JSONL
.venv/Scripts/python.exe -m training.dp_labels --split all
.venv/Scripts/python.exe -m training.format_sft --split all

# 2. tokenizer / label mask 校验
.venv/Scripts/python.exe -m training.sft_data
.venv/Scripts/python.exe -m training.selftest
.venv/Scripts/python.exe -m training.selftest_sft

# 3. CPU smoke test（1 步，约 20 秒）
.venv/Scripts/python.exe -m training.sft_train \
  --max-train-samples 2 --max-eval-samples 2 \
  --subset-mode first --max-steps 1 --eval-steps 1 \
  --output-dir results/sft/one_step

# 4. 小样本过拟合检查（4 条样本，80 步；CPU 约 9 分钟）
.venv/Scripts/python.exe -m training.sft_train \
  --max-train-samples 4 --max-eval-samples 4 \
  --subset-mode first --max-steps 80 --learning-rate 3e-4 \
  --lora-r 16 --lora-alpha 32 \
  --logging-steps 10 --eval-steps 40 \
  --output-dir results/sft/overfit_4

# 5. 贪心生成格式/动作评估
.venv/Scripts/python.exe -m training.eval_sft \
  --adapter results/sft/overfit_4/adapter \
  --split train --limit 4
```

完整训练（GPU 机器；下面的 checkpoint 需先下载）：

```bash
.venv/Scripts/python.exe -m training.sft_train \
  --model models/Qwen2.5-1.5B-Instruct \
  --output-dir results/sft/qwen25_15b_lora_v1 \
  --per-device-train-batch-size 2 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --num-epochs 2 \
  --gradient-checkpointing
```

## Smoke test 结果

| 运行 | 数据 | 末段 loss | 贪心生成 parse | exact match | 说明 |
|---|---|---:|---:|---:|---|
| 基座 Qwen2.5-0.5B-Instruct | train 前 8 条 | — | 0.000 | 0.000 | 输出 markdown + 9 个动作 |
| LoRA overfit_8 | train 前 8 条，40 步 | 0.171 | 1.000 | 0.000 | 学会 JSON 格式，但动作模式坍缩 |
| LoRA overfit_4 | train 前 4 条，80 步 | 0.004 | 1.000 | 1.000 | 4 条可完全复现 |
| LoRA overfit_4 | val 前 8 条 | — | 0.750 | 0.000 | 4 条过拟合不泛化；parse 0.75，position 0.528 |

“末段 loss”是 `trainer_state.json` 最后一个日志窗口的平均 loss；整轮 run 平均
loss 见各目录 `metrics.json`（overfit_8 为 0.361，overfit_4 为 0.143）。
汇总保存在 `results/sft/smoke_summary.json`。结论：

- chat template、completion-only mask、LoRA 保存/加载、贪心解析链路均正确；
- 0.5B + 4 条样本可以把格式和动作序列都过拟合到 100%；
- 4 条样本的 held-out 结果说明这不能替代正式训练，不能把 smoke test 当作策略能力；
- 下一步必须在 GPU 上用全量 4,328 条训练并看 held-out 动作准确率和经济性。

## Tokenization 约定

- Qwen chat template 渲染 `system`/`user`/`assistant`；
- prompt 为 `messages[:-1] + add_generation_prompt=True`；
- full 为完整 `messages`，并删除 Qwen 模板在 `<|im_end|>` 后追加的换行，
  使训练目标与贪心生成一致；
- prompt token 的 label 全部设为 `-100`，只在 assistant JSON 和
  `<|im_end|>` 上计算 loss；
- 不截断：当前所有样本 ≤ 1,003 token，`max_length=1024`；
- padding 只在 batch 内动态进行，padding label 为 `-100`。

Qwen2.5-0.5B-Instruct tokenizer 统计：

| split | 样本 | 总 token p50 | 总 token max | prompt p50 | completion p50 | completion max |
|---|---:|---:|---:|---:|---:|---:|
| train | 4,328 | 972 | 1,003 | 941 | 31 | 35 |
| val | 1,457 | 972 | 998 | 941 | 31 | 35 |
| test | 1,452 | 973 | 1,002 | 941 | 31 | 35 |

## 数据契约

- 模型输入：未来 24 小时 forecast v0 预测、当前 SOC、BESS/电网参数、9 档动作空间；
- 模型输出：6 个归一化动作，每个动作属于
  `[-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1]`；
- 标签来源：预测约束 DP，不是完美预见 DP；
- prompt 中没有未来实际风光/负荷、执行成本或奖励；
- `metadata` 中的 `actual_*` 字段只用于离线评估，训练时不会进入 messages。

## CPU 限制

单步（batch=1，约 1,000 token）实测约 7–14 秒（首次 step 有额外开销）。
4,328 条样本训练一个 epoch 约需 9–12 小时，因此本机只适合 smoke test，不适合
正式 SFT。正式训练需要 CUDA GPU；若显存不足，优先启用
`--gradient-checkpointing`，并先把模型控制在 1.5B–3B 级别。0.5B 仅用于确认
格式可学、mask 正确、生成可解析。

## 开训前检查

1. 确认最终 Qwen checkpoint（版本、tokenizer、上下文长度、许可）；
2. 在 GPU 环境重新锁定依赖和 CUDA wheel；
3. 先跑 8–32 条样本的过拟合，要求生成 JSON 解析率明显上升；
4. 再跑完整训练集，保存配置、随机种子、显存和验证指标；
5. 用 `eval_sft.py` 检查 held-out 解析率/动作准确率，再做经济性评估；
6. 之后才进入 RFT 对照和 GRPO。
