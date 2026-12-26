"""K-Means 用户聚类分群：肘部法则选 K、PCA 可视化、按真实均值生成画像。

修正说明（相对原始 ipynb）：
原始代码用写死的 cluster_descriptions 字典标注画像，与真实聚类均值不符
（例如消费最高的簇被标成"低价值"）。此处改为按聚类真实均值动态生成画像，
保证"标签=数据"。
"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import FIG_DIR, RESULT_DIR, CLUSTER_FEATURES, RANDOM_STATE, setup_cn_font

setup_cn_font()


def _save(fig, name: str):
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[聚类] 已保存: {name}")


def elbow_method(df: pd.DataFrame, features: list, k_max: int = 10) -> None:
    """肘部法则：绘制 K=1..k_max 的 WCSS 曲线。"""
    X = df[features]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    wcss = []
    for k in range(1, k_max + 1):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(Xs)
        wcss.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, k_max + 1), wcss, marker="o", linestyle="--")
    ax.set_title("肘部法则确定最佳聚类数量")
    ax.set_xlabel("聚类数量 K")
    ax.set_ylabel("WCSS（簇内平方和）")
    _save(fig, "elbow_method.png")

    # 打印 WCSS 供论文引用
    for k, w in zip(range(1, k_max + 1), wcss):
        print(f"K={k}: WCSS={w:.2f}")


def build_profiles(profile_df: pd.DataFrame) -> pd.DataFrame:
    """基于真实聚类均值动态生成画像标签与业务描述。

    画像逻辑：
      - 价值分 = 0.4*消费rank + 0.2*通话rank + 0.2*流量rank + 0.2*在网rank（rank 0~3）
      - 消费低但在网长 => "潜在价值用户（存量待挖掘）"
      - 其余按价值分命名 高/中/低 价值用户
    返回带 画像标签/描述/占比 的 DataFrame。
    """
    prof = profile_df.copy()
    feat_ranks = {}
    for f in CLUSTER_FEATURES:
        feat_ranks[f] = prof[f].rank(ascending=True)  # 0~3

    score = (
        0.4 * feat_ranks["ACCT_FEE"]
        + 0.2 * feat_ranks["CALL_DURA"]
        + 0.2 * feat_ranks["TOTAL_FLUX"]
        + 0.2 * feat_ranks["INNET_MONTH"]
    )
    prof["价值分"] = score

    labels, descs = [], []
    for _, row in prof.iterrows():
        # 按当前行计算各特征高低标签
        def _lbl(s):
            lo, hi = prof[s].min(), prof[s].max()
            if hi == lo:
                return "中"
            r = (row[s] - lo) / (hi - lo)
            return "高" if r >= 0.66 else ("中" if r >= 0.33 else "低")

        fee_l, call_l, flux_l, innet_l = _lbl("ACCT_FEE"), _lbl("CALL_DURA"), _lbl("TOTAL_FLUX"), _lbl("INNET_MONTH")

        if fee_l == "低" and innet_l == "高":
            label = "潜在价值用户"
            desc = f"在网时间长({innet_l})但消费低({fee_l})，存量用户待挖掘"
        elif row["价值分"] >= 3.2:
            label = "高价值用户"
            desc = f"消费{fee_l}、通话{call_l}、流量{flux_l}、在网{innet_l}"
        elif row["价值分"] >= 1.6:
            label = "中等价值用户"
            desc = f"消费{fee_l}、通话{call_l}、流量{flux_l}、在网{innet_l}"
        else:
            label = "低价值用户"
            desc = f"消费{fee_l}、通话{call_l}、流量{flux_l}、在网{innet_l}"
        labels.append(label)
        descs.append(desc)

    prof["画像标签"] = labels
    prof["画像描述"] = descs
    prof["占比"] = prof["占比"]
    return prof


def cluster_users(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """执行 K-Means 聚类 + PCA 可视化，返回带 CLUSTER 标签的 DataFrame。"""
    X = df[CLUSTER_FEATURES]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    df = df.copy()
    df["CLUSTER"] = km.fit_predict(Xs)

    # PCA 降维可视化
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_res = pca.fit_transform(Xs)
    df["PCA1"] = pca_res[:, 0]
    df["PCA2"] = pca_res[:, 1]

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(x="PCA1", y="PCA2", hue="CLUSTER", data=df, palette="viridis", s=40, alpha=0.7, ax=ax)
    ax.set_title("用户聚类结果可视化（PCA 降维）")
    _save(fig, "cluster_visualization.png")

    # 群组真实特征均值
    profile_df = df.groupby("CLUSTER")[CLUSTER_FEATURES].mean().round(2)
    counts = df.groupby("CLUSTER").size()
    profile_df["占比"] = (counts / len(df) * 100).round(2)

    # 动态画像
    profile_df = build_profiles(profile_df)

    print("\n不同群组的特征分析（真实均值）:")
    print(profile_df.to_string())

    # 群组特征对比柱状图
    fig, ax = plt.subplots(figsize=(10, 6))
    profile_df[CLUSTER_FEATURES].plot(kind="bar", ax=ax, colormap="viridis")
    ax.set_title("不同群组的特征对比")
    ax.set_xlabel("群组")
    ax.set_ylabel("平均值")
    ax.legend(loc="upper right")
    ax.tick_params(axis="x", rotation=0)
    _save(fig, "cluster_features.png")

    # 画像标签映射回主表
    label_map = profile_df["画像标签"].to_dict()
    desc_map = profile_df["画像描述"].to_dict()
    df["CLUSTER_DESC"] = df["CLUSTER"].map(label_map)

    # 群组分布图
    fig, ax = plt.subplots(figsize=(9, 5))
    order = df["CLUSTER_DESC"].value_counts().index
    sns.countplot(x="CLUSTER_DESC", data=df, order=order, palette="viridis", ax=ax)
    ax.set_title("用户群组分布")
    ax.set_xlabel("群组类型")
    ax.set_ylabel("用户数量")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, "cluster_distribution.png")

    # 导出画像表
    profile_df.to_csv(RESULT_DIR / "cluster_profiles.csv", encoding="utf-8-sig")
    print(f"[聚类] 画像表已导出: {RESULT_DIR / 'cluster_profiles.csv'}")
    return df
