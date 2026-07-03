import sys
sys.path.append("/root/Kronos")

import pandas as pd
import numpy as np
from model import Kronos, KronosTokenizer, KronosPredictor


# =========================
# 1. 参数配置
# =========================

# 你的 Alibaba 09988 5min K线数据路径
#DATA_PATH = "/root/Kronos/data/HK_ali_09988_kline_5min_all.csv"

# 如果你实际用的是 demo 文件，可以改成：
DATA_PATH = "/root/Kronos/data/XSHG_5min_600977.csv"

LOOKBACK = 400          # Kronos 输入过去400根K线
PRED_LEN = 12           # 预测未来12根5min K线，约1小时
STEP = 12               # 每隔12根K线生成一次信号，约1小时交易一次
MAX_POINTS = 1000       # demo先跑1000个信号，跑通后可以改大

COST_RATE = 0.0002      # 单边交易成本，2 bps
ROLLING_WINDOW = 100    # 用过去100个score计算分位数阈值
BUY_QUANTILE = 0.50     # score进入过去100次预测的前30%才买入

SAVE_SIGNAL_PATH = "/root/Kronos/ali_kronos_factor_signal_v2.csv"
SAVE_RESULT_PATH = "/root/Kronos/ali_kronos_factor_backtest_v2.csv"


# =========================
# 2. 工具函数
# =========================

def max_drawdown(ret: pd.Series) -> float:
    ret = ret.fillna(0)
    nav = (1 + ret).cumprod()
    peak = nav.cummax()
    drawdown = nav / peak - 1
    return float(drawdown.min())


def annualized_return(ret: pd.Series, periods_per_year: int) -> float:
    ret = ret.dropna()
    if len(ret) == 0:
        return np.nan

    total_return = (1 + ret).prod()

    if total_return <= 0:
        return -1.0

    ann_ret = total_return ** (periods_per_year / len(ret)) - 1
    return float(ann_ret)


def information_ratio(ret: pd.Series, periods_per_year: int) -> float:
    ret = ret.dropna()
    if len(ret) == 0 or ret.std() == 0:
        return np.nan

    return float(ret.mean() / ret.std() * np.sqrt(periods_per_year))


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    兼容不同CSV格式。
    最终统一成：
    timestamps, open, high, low, close, volume, amount
    """
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # 时间列兼容
    if "timestamps" not in df.columns:
        if "datetime" in df.columns:
            df = df.rename(columns={"datetime": "timestamps"})
        elif "date" in df.columns:
            df = df.rename(columns={"date": "timestamps"})
        elif "time" in df.columns:
            df = df.rename(columns={"time": "timestamps"})
        else:
            raise ValueError(f"Cannot find timestamp column. Current columns: {df.columns.tolist()}")

    required_cols = ["open", "high", "low", "close"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}. Current columns: {df.columns.tolist()}")

    if "volume" not in df.columns:
        df["volume"] = 0.0

    # amount 如果没有，或者全是0，就用 close * volume 近似
    if "amount" not in df.columns:
        df["amount"] = df["close"] * df["volume"]
    else:
        if df["amount"].fillna(0).abs().sum() == 0:
            df["amount"] = df["close"] * df["volume"]

    df["timestamps"] = pd.to_datetime(df["timestamps"])
    df = df.sort_values("timestamps").reset_index(drop=True)

    cols = ["timestamps", "open", "high", "low", "close", "volume", "amount"]
    df = df[cols].dropna().reset_index(drop=True)

    return df


# =========================
# 3. 读取数据
# =========================

print("Loading data:", DATA_PATH)

raw_df = pd.read_csv(DATA_PATH)
df = normalize_columns(raw_df)

print("Data loaded.")
print("shape:", df.shape)
print("start:", df["timestamps"].iloc[0])
print("end:", df["timestamps"].iloc[-1])
print(df.head())


# =========================
# 4. 加载 Kronos
# =========================

print("\nLoading Kronos tokenizer/model...")

tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
predictor = KronosPredictor(model, tokenizer, max_context=512)

print("Kronos loaded.")


# =========================
# 5. 滚动生成 Kronos 预测因子
# =========================

records = []
count = 0

for i in range(LOOKBACK, len(df) - PRED_LEN):
    # 每隔 STEP 根K线预测一次
    if (i - LOOKBACK) % STEP != 0:
        continue

    x_part = df.iloc[i - LOOKBACK:i].copy()
    y_part = df.iloc[i:i + PRED_LEN].copy()

    x_df = x_part[["open", "high", "low", "close", "volume", "amount"]]
    x_timestamp = x_part["timestamps"]
    y_timestamp = y_part["timestamps"]

    try:
        pred_df = predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=PRED_LEN,
            T=1.0,
            top_p=0.9,
            sample_count=1,
        )

        last_close = float(x_df["close"].iloc[-1])

        # 预测未来第 PRED_LEN 根K线的 close
        pred_close = float(pred_df["close"].iloc[-1])

        # 真实未来第 PRED_LEN 根K线的 close
        actual_close = float(df.loc[i + PRED_LEN - 1, "close"])

        # Kronos 预测因子：预测未来收益
        score = pred_close / last_close - 1

        # 真实未来收益标签
        future_ret = actual_close / last_close - 1

        records.append({
            "timestamps": df.loc[i, "timestamps"],
            "last_close": last_close,
            "actual_close": actual_close,
            "pred_close": pred_close,
            "score": score,
            "future_ret": future_ret,
        })

        count += 1

        if count % 20 == 0:
            print(f"generated signals: {count}")

        if count >= MAX_POINTS:
            break

    except Exception as e:
        print(
            "Prediction error at index:",
            i,
            "time:",
            df.loc[i, "timestamps"],
            "error:",
            repr(e),
        )


signal = pd.DataFrame(records)

if signal.empty:
    raise RuntimeError("No Kronos signal generated. Please check data path, LOOKBACK, and PRED_LEN.")

signal.to_csv(SAVE_SIGNAL_PATH, index=False)

print("\nSignal generated.")
print("signal shape:", signal.shape)
print(signal.head())
print("saved signal to:", SAVE_SIGNAL_PATH)


# =========================
# 6. 因子 IC / Rank IC
# =========================

ic = signal["score"].corr(signal["future_ret"], method="pearson")
rank_ic = signal["score"].corr(signal["future_ret"], method="spearman")


# =========================
# 7. 新策略：滚动分位数 long/cash
# =========================

# 用过去 ROLLING_WINDOW 个 score 的 BUY_QUANTILE 分位数作为买入阈值
signal["score_threshold"] = signal["score"].rolling(ROLLING_WINDOW).quantile(BUY_QUANTILE)

# 只有当前 score 高于历史70%分位数时才做多
signal["raw_position"] = (
    signal["score"] > signal["score_threshold"]
).astype(float)

# 前 ROLLING_WINDOW 个点没有足够历史，不交易
signal.loc[signal["score_threshold"].isna(), "raw_position"] = 0.0

# 防止未来函数：当前信号，下一期才生效
signal["position"] = signal["raw_position"].shift(1).fillna(0.0)

# 换手与成本
signal["turnover"] = signal["position"].diff().abs().fillna(signal["position"].abs())
signal["cost"] = signal["turnover"] * COST_RATE

# 策略收益：持仓 × 未来收益 - 成本
signal["strategy_ret_before_cost"] = signal["position"] * signal["future_ret"]
signal["strategy_ret_after_cost"] = signal["strategy_ret_before_cost"] - signal["cost"]

# benchmark：一直持有 Alibaba
signal["benchmark_ret"] = signal["future_ret"]

# 超额收益
signal["excess_ret_after_cost"] = signal["strategy_ret_after_cost"] - signal["benchmark_ret"]


# =========================
# 8. 绩效指标
# =========================

# 港股一天约 66 根5min K线
# STEP=12 表示每12根生成一次信号，一天约 66 / 12 个信号
periods_per_year = int((66 / STEP) * 252)

strategy_ann_ret = annualized_return(signal["strategy_ret_after_cost"], periods_per_year)
strategy_ir = information_ratio(signal["strategy_ret_after_cost"], periods_per_year)
strategy_mdd = max_drawdown(signal["strategy_ret_after_cost"])

excess_ann_ret = annualized_return(signal["excess_ret_after_cost"], periods_per_year)
excess_ir = information_ratio(signal["excess_ret_after_cost"], periods_per_year)
excess_mdd = max_drawdown(signal["excess_ret_after_cost"])

benchmark_ann_ret = annualized_return(signal["benchmark_ret"], periods_per_year)
benchmark_ir = information_ratio(signal["benchmark_ret"], periods_per_year)
benchmark_mdd = max_drawdown(signal["benchmark_ret"])


# =========================
# 9. 诊断信息
# =========================

print("\n========== Trading Diagnostics ==========")
print("signals:", len(signal))
print("start:", signal["timestamps"].iloc[0])
print("end:", signal["timestamps"].iloc[-1])
print("periods_per_year:", periods_per_year)

print("\nscore statistics:")
print("mean score:", signal["score"].mean())
print("std score:", signal["score"].std())
print("min score:", signal["score"].min())
print("max score:", signal["score"].max())
print("positive score ratio:", (signal["score"] > 0).mean())

print("\nposition statistics:")
print("position ratio:", signal["position"].mean())
print("avg turnover:", signal["turnover"].mean())
print("total turnover:", signal["turnover"].sum())
print("total cost:", signal["cost"].sum())

print("\nreturn statistics:")
print("strategy total return:", (1 + signal["strategy_ret_after_cost"]).prod() - 1)
print("benchmark total return:", (1 + signal["benchmark_ret"]).prod() - 1)
print("excess total return:", (1 + signal["excess_ret_after_cost"]).prod() - 1)


# =========================
# 10. 输出类似 Qlib 的结果
# =========================

print("\n========== Kronos Factor Analysis ==========")
print(f"IC: {ic:.6f}")
print(f"Rank IC: {rank_ic:.6f}")

print("\n========== Strategy Return After Cost ==========")
print(f"annualized_return: {strategy_ann_ret:.6f}")
print(f"information_ratio: {strategy_ir:.6f}")
print(f"max_drawdown: {strategy_mdd:.6f}")

print("\n========== Excess Return After Cost ==========")
print(f"annualized_excess_return: {excess_ann_ret:.6f}")
print(f"excess_information_ratio: {excess_ir:.6f}")
print(f"excess_max_drawdown: {excess_mdd:.6f}")

print("\n========== Benchmark Buy-and-Hold ==========")
print(f"benchmark_annualized_return: {benchmark_ann_ret:.6f}")
print(f"benchmark_information_ratio: {benchmark_ir:.6f}")
print(f"benchmark_max_drawdown: {benchmark_mdd:.6f}")


# =========================
# 11. 保存结果
# =========================

signal.to_csv(SAVE_RESULT_PATH, index=False)

print("\nSaved signal to:", SAVE_SIGNAL_PATH)
print("Saved backtest result to:", SAVE_RESULT_PATH)