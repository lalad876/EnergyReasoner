
from pathlib import Path
import pandas as pd
import numpy as np

# ======================================
# 1. 参数配置
# ======================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "cleaned"
SAVE_DIR = ROOT / "results" / "forecasting"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 168
HORIZON = 24

TARGETS = ["solar_mw", "wind_mw", "load_mw"]
QUANTILES = [0.1, 0.5, 0.9]

# ======================================
# 2. 读取数据
# ======================================

train = pd.read_csv(
    DATA_DIR / "train.csv",
    parse_dates=["timestamp"]
)

val = pd.read_csv(
    DATA_DIR / "val.csv",
    parse_dates=["timestamp"]
)

df = pd.concat([train, val])

df = df.set_index("timestamp").sort_index()

assert not df.index.duplicated().any()

assert (
    df.index.to_series().diff().dropna()
    == pd.Timedelta(hours=1)
).all()

# ======================================
# 3. 构建预测窗口
# ======================================

def build_windows(df, start_year, end_year):

    input_cols = [
        f"{col}_input" for col in TARGETS
    ]

    inputs = df[input_cols].to_numpy(dtype=float)
    actual = df[TARGETS].to_numpy(dtype=float)

    timestamps = []
    predictions = []
    labels = []

    skipped = 0

    for i in range(
        LOOKBACK,
        len(df) - HORIZON + 1
    ):

        timestamp = df.index[i]

        # 每天UTC 00:00预测未来24小时
        if timestamp.hour != 0:
            continue

        if not start_year <= timestamp.year <= end_year:
            continue

        # 历史168小时
        x = inputs[i - LOOKBACK:i]

        # 未来24小时真实值
        y = actual[i:i + HORIZON]

        # 跳过包含无效数据的窗口
        if not np.isfinite(x).all():
            skipped += 1
            continue

        if not np.isfinite(y).all():
            skipped += 1
            continue

        # 前一天同期预测
        pred = x[-HORIZON:]

        timestamps.append(timestamp)
        predictions.append(pred)
        labels.append(y)

    if not predictions:
        raise ValueError("没有有效预测窗口")

    print(
        f"{start_year}-{end_year}："
        f"有效窗口 {len(predictions)}，"
        f"剔除窗口 {skipped}"
    )

    return (
        timestamps,
        np.stack(predictions),
        np.stack(labels)
    )


# ======================================
# 4. 构建训练与验证窗口
# ======================================

_, train_pred, train_true = build_windows(
    df, 2015, 2017
)

val_time, val_pred, val_true = build_windows(
    df, 2018, 2018
)

print("训练预测维度：", train_pred.shape)
print("验证预测维度：", val_pred.shape)

# ======================================
# 5. 估计历史误差分布
# ======================================

residuals = train_true - train_pred

offsets = np.quantile(
    residuals,
    QUANTILES,
    axis=0
).transpose(1, 2, 0)

print("误差分位数维度：", offsets.shape)

# ======================================
# 6. 构建概率预测
# ======================================

pred = val_pred[..., None] + offsets

# 功率不能为负数
pred = np.maximum(pred, 0)

p10 = pred[..., 0]
p50 = pred[..., 1]
p90 = pred[..., 2]

assert np.all(p10 <= p50)
assert np.all(p50 <= p90)

# ======================================
# 7. 评价指标
# ======================================

def pinball_loss(y, y_pred, q):

    error = y - y_pred

    return np.mean(
        np.maximum(
            q * error,
            (q - 1) * error
        )
    )


results = []

for j, name in enumerate(TARGETS):

    y = val_true[:, :, j]

    lower = p10[:, :, j]
    median = p50[:, :, j]
    upper = p90[:, :, j]

    mae = np.mean(np.abs(y - median))

    rmse = np.sqrt(
        np.mean((y - median) ** 2)
    )

    picp = np.mean(
        (y >= lower) & (y <= upper)
    )

    mpiw = np.mean(upper - lower)

    loss = np.mean([
        pinball_loss(y, lower, 0.1),
        pinball_loss(y, median, 0.5),
        pinball_loss(y, upper, 0.9)
    ])

    results.append({
        "target": name,
        "MAE": mae,
        "RMSE": rmse,
        "Pinball_Loss": loss,
        "PICP": picp,
        "MPIW": mpiw
    })

metrics = pd.DataFrame(results)

print("\n预测评价结果：")
print(metrics.round(4).to_string(index=False))

metrics.to_csv(
    SAVE_DIR / "seasonal_naive_metrics.csv",
    index=False
)

# ======================================
# 8. 保存预测结果
# ======================================

records = []

for i, origin in enumerate(val_time):

    for h in range(HORIZON):

        for j, name in enumerate(TARGETS):

            records.append({
                "forecast_origin": origin,
                "timestamp": origin + pd.Timedelta(hours=h),
                "horizon": h + 1,
                "target": name,
                "actual": val_true[i, h, j],
                "p10": p10[i, h, j],
                "p50": p50[i, h, j],
                "p90": p90[i, h, j]
            })

pd.DataFrame(records).to_csv(
    SAVE_DIR / "seasonal_naive_predictions.csv",
    index=False
)

print("\nSeasonal Naive 概率预测完成！")
print("保存位置：", SAVE_DIR)
