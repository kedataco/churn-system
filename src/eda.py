"""EDA 探索性可视化：输出全部图表到 output/figures/。"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from .config import FIG_DIR, setup_cn_font

setup_cn_font()
sns.set_style("whitegrid")


def _save(fig, name: str):
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[EDA] 已保存: {name}")


def plot_eda(df: pd.DataFrame) -> None:
    """绘制全套 EDA 图。"""

    # 1) 性别分布（饼图）
    fig, ax = plt.subplots(figsize=(7, 5))
    g = df["CUST_SEX"].value_counts().sort_index()
    labels = {1.0: "男", 2.0: "女", 3.0: "未知"}
    ax.pie(g.values, labels=[labels.get(k, str(k)) for k in g.index],
           autopct="%1.1f%%", colors=["#66b3ff", "#ff9999", "#99ff99"])
    ax.set_title("用户性别分布")
    _save(fig, "gender_distribution.png")

    # 2) 年龄分布
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["CERT_AGE"], bins=20, kde=True, color="skyblue", ax=ax)
    ax.set_title("用户年龄分布")
    ax.set_xlabel("年龄")
    ax.set_ylabel("用户数量")
    _save(fig, "age_distribution.png")

    # 3) 星座分布
    fig, ax = plt.subplots(figsize=(11, 5))
    df["CONSTELLATION_DESC"].value_counts().plot(kind="bar", color="orange", ax=ax)
    ax.set_title("用户星座分布")
    ax.set_xlabel("星座")
    ax.set_ylabel("用户数量")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, "constellation_distribution.png")

    # 4) VIP 等级消费箱线图
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(x="VIP_LVL", y="ACCT_FEE", data=df, ax=ax)
    ax.set_title("不同 VIP 等级用户的消费金额分布")
    ax.set_xlabel("VIP等级")
    ax.set_ylabel("消费金额(元)")
    _save(fig, "vip_fee_distribution.png")

    # 5) 通话时长与流量关系散点图
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(x="CALL_DURA", y="TOTAL_FLUX", hue="VIP_LVL", data=df,
                    palette="viridis", alpha=0.5, ax=ax)
    ax.set_title("通话时长与流量使用关系")
    ax.set_xlabel("通话时长(秒)")
    ax.set_ylabel("流量使用(MB)")
    _save(fig, "call_flux_relation.png")

    # 6) 性别消费对比
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(x="CUST_SEX", y="ACCT_FEE", data=df, ax=ax)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["男", "女", "未知"])
    ax.set_title("不同性别用户的消费金额对比")
    ax.set_xlabel("性别")
    ax.set_ylabel("消费金额(元)")
    _save(fig, "gender_fee_comparison.png")

    # 7) 流失/非流失多维对比
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    pairs = [("ACCT_FEE", "消费金额(元)"), ("CALL_DURA", "通话时长(秒)"),
             ("TOTAL_FLUX", "流量使用(MB)"), ("INNET_MONTH", "在网时长(月)")]
    for ax, (col, ylab) in zip(axes.flat, pairs):
        sns.boxplot(x="IS_LOST", y=col, data=df, ax=ax)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["非流失", "流失"])
        ax.set_title(f"流失对比：{ylab}")
        ax.set_xlabel("是否流失")
        ax.set_ylabel(ylab)
    fig.tight_layout()
    _save(fig, "churn_comparison.png")
