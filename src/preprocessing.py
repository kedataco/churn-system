"""数据预处理：清洗、异常处理、衍生特征、标准化。

相对原始 ipynb 的修正：
1. 缺失值按列策略填充（数值列用中位数，避免 0 污染统计量）；
2. CERT_AGE=0 视为异常剔除（原代码未处理"0 岁"）；
3. 衍生特征除零保护（CALL_DAYS/CDR_NUM 为 0 时置 0，避免 inf/NaN）；
4. 负值剔除保留（数值特征须非负）。
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import DERIVED_FEATURES, CLUSTER_FEATURES

# 极端离群值上限分位（对聚类特征截断，防止 K-Means 被离群点拉出孤立簇）
OUTLIER_QUANTILE = 0.999


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """数据清洗。返回清洗后的 DataFrame 副本。"""
    df = df.copy()

    # 1) 缺失值：数值列用中位数填充（保持分布，避免 0 污染）；字符串列用 '未知'
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].isna().any():
            df[col] = df[col].fillna("未知")

    # 2) 异常剔除：数值特征必须非负（剔除负值）
    for col in numeric_cols:
        df = df[df[col] >= 0]

    # 3) 年龄异常：CERT_AGE<=0 视为无效记录剔除；>100 同样剔除
    if "CERT_AGE" in df.columns:
        df = df[(df["CERT_AGE"] > 0) & (df["CERT_AGE"] <= 100)]

    # 4) 主叫/被叫天数异常：不得大于当月天数上限 31
    for col in ("CALL_DAYS", "CALLING_DAYS", "CALLED_DAYS"):
        if col in df.columns:
            df = df[df[col] <= 31]

    # 5) 极端离群值：聚类特征超过 99.9 分位视为异常记录剔除（如单月通话时长 133 万秒）
    for col in CLUSTER_FEATURES:
        if col in df.columns:
            cap = df[col].quantile(OUTLIER_QUANTILE)
            df = df[df[col] <= cap]

    df = df.reset_index(drop=True)
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """衍生特征：日均通话、日均流量、单次通话时长。带除零保护。"""
    df = df.copy()

    def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
        return np.where(b > 0, a / np.where(b > 0, b, np.nan), 0.0)

    df["CALL_PER_DAY"] = _safe_div(df["CALL_DURA"], df["CALL_DAYS"])
    df["FLUX_PER_DAY"] = _safe_div(df["TOTAL_FLUX"], df["CALL_DAYS"])
    df["CALL_PER_CDR"] = _safe_div(df["CALL_DURA"], df["CDR_NUM"])
    return df


def standardize(X: pd.DataFrame, scaler: StandardScaler = None):
    """标准化。返回 (X_scaled, scaler)。传入已拟合 scaler 可复用（测试集）。"""
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X_scaled, scaler
