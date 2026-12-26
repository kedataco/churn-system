"""运营商用户行为分析与流失预测系统 - Streamlit Web 界面。

启动：streamlit run app.py
五大模块：数据概览 / 探索性可视化 / 用户聚类分群 / 流失预测 / 大模型智能分析
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import FIG_DIR, RESULT_DIR
from src.llm_client import LLMClient

st.set_page_config(page_title="运营商用户行为分析与流失预测系统", layout="wide",
                   page_icon="📊")


# ---------- 缓存：模块一结果（只读优先；结果缺失时才运行全流程） ----------
# 必需结果文件：齐全则直接读取（秒开、不重算）；缺失则自动跑全流程生成。
_REQUIRED_RESULTS = [
    "cluster_profiles.csv", "model_comparison.csv",
    "metrics.json", "high_risk_users.csv", "meta.json",
]
_REQUIRED_FIGS = [
    "elbow_method.png", "cluster_visualization.png", "roc_curve.png",
]


def _results_ready() -> bool:
    return all((RESULT_DIR / f).exists() for f in _REQUIRED_RESULTS) and \
        all((FIG_DIR / f).exists() for f in _REQUIRED_FIGS)


@st.cache_data(show_spinner="正在读取已生成的分析结果……")
def run_analysis() -> dict:
    if _results_ready():
        # 只读模式：直接读取 output/results 中已生成的结果文件
        meta = json.load(open(RESULT_DIR / "meta.json", encoding="utf-8"))
        risk = pd.read_csv(RESULT_DIR / "high_risk_users.csv", encoding="utf-8-sig")
        print(f"[Web] 只读模式：直接读取已有结果（{meta.get('updated_at', '')}）")
        return {
            "df_info_rows": meta["cleaned_rows"],
            "risk": risk,
            "mode": "read",
        }
    # 结果缺失：自动运行全流程生成
    from src.pipeline import run_all
    r = run_all(verbose=False)
    return {
        "df_info_rows": len(r.df),
        "risk": r.risk,
        "mode": "computed",
    }


@st.cache_data(show_spinner="读取画像表……")
def load_profiles() -> pd.DataFrame:
    return pd.read_csv(RESULT_DIR / "cluster_profiles.csv", encoding="utf-8-sig")


@st.cache_data(show_spinner="读取评估指标……")
def load_metrics() -> dict:
    return json.load(open(RESULT_DIR / "metrics.json", encoding="utf-8"))


def fig_path(name: str) -> str:
    return str(FIG_DIR / name)


@st.cache_data(show_spinner="读取数据概览……")
def load_preview() -> tuple:
    df = pd.read_csv("data/user_info_screen.csv", encoding="gbk")
    return df.head(5), df.describe(), len(df)


# ---------- 页面 ----------
st.title("📊 运营商用户行为分析与流失预测系统")
st.caption("数据预处理 → 探索性可视化 → K-Means 用户分群 → 随机森林流失预测 → 大模型智能分析")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["数据概览", "探索性可视化", "用户聚类分群", "流失预测", "大模型智能分析"])

# ================= 1 数据概览 =================
with tab1:
    st.header("数据概览")
    data = run_analysis()
    head5, desc, total = load_preview()
    st.metric("原始样本量", f"{total:,}")
    st.metric("清洗后样本量", f"{data['df_info_rows']:,}")
    st.metric("特征维度", "35")
    st.metric("流失率", "1.4%")

    st.subheader("原始数据样例")
    st.dataframe(head5)
    st.subheader("字段统计")
    st.dataframe(desc)

# ================= 2 EDA =================
with tab2:
    st.header("探索性可视化分析")
    col = st.columns(2)
    for i, name in enumerate([
        "gender_distribution.png", "age_distribution.png", "constellation_distribution.png",
        "vip_fee_distribution.png", "call_flux_relation.png", "gender_fee_comparison.png",
        "churn_comparison.png"]):
        with col[i % 2]:
            st.image(fig_path(name), use_container_width=True)

# ================= 3 聚类 =================
with tab3:
    st.header("用户聚类分群（K-Means + 肘部法则 + PCA）")
    c1, c2 = st.columns(2)
    with c1:
        st.image(fig_path("elbow_method.png"), use_container_width=True,
                 caption="肘部法则确定最优 K=4")
        st.image(fig_path("cluster_visualization.png"), use_container_width=True,
                 caption="PCA 降维聚类可视化")
    with c2:
        st.image(fig_path("cluster_features.png"), use_container_width=True,
                 caption="四类群组特征对比")
        st.image(fig_path("cluster_distribution.png"), use_container_width=True,
                 caption="群组分布")
    st.subheader("四类用户画像（基于真实聚类均值）")
    st.dataframe(load_profiles())

# ================= 4 流失预测 =================
with tab4:
    st.header("流失预测（决策树 vs 随机森林，SMOTE 不平衡处理）")
    c1, c2 = st.columns(2)
    with c1:
        st.image(fig_path("roc_curve.png"), use_container_width=True, caption="ROC 曲线对比")
        st.image(fig_path("confusion_matrix.png"), use_container_width=True, caption="混淆矩阵")
    with c2:
        st.image(fig_path("feature_importance.png"), use_container_width=True, caption="特征重要性")
        st.subheader("模型评估对比")
        st.dataframe(load_metrics())
    st.subheader("高流失风险用户清单（Top 100）")
    st.dataframe(data["risk"].head(100))

# ================= 5 大模型智能分析 =================
with tab5:
    st.header("大模型智能分析（模块二）")
    st.sidebar.header("大模型配置")
    provider = st.sidebar.selectbox("提供商", ["mock", "deepseek", "doubao", "qwen"],
                                    help="mock 为模拟模式（无需密钥）；真实模式需填写对应 API Key")
    api_key = st.sidebar.text_input("API Key（真实模式必填，不会写入代码）",
                                    type="password")
    st.sidebar.caption("真实模式请将 Key 填入后点击下方生成按钮")

    col = st.columns(3)
    with col[0]:
        gen_report = st.button("📄 生成运营分析报告")
    with col[1]:
        gen_diag = st.button("🧑 生成单用户诊断")
    with col[2]:
        gen_copy = st.button("✉️ 生成分群营销文案")

    try:
        client = LLMClient(provider=provider, api_key=api_key or None)
    except RuntimeError as e:
        st.warning(str(e))
        client = None

    if client is None:
        st.info("请配置大模型（或使用 mock 模式）后生成内容。")
    else:
        profiles = load_profiles()
        metrics = load_metrics()

        if gen_report:
            summary = {
                "样本量": data["df_info_rows"],
                "四类用户画像": profiles[["画像标签", "画像描述", "占比"]].to_dict("records"),
                "模型对比": metrics,
            }
            with st.spinner("大模型生成中……"):
                st.markdown(client.generate_operation_report(summary))
        if gen_diag:
            user = data["risk"].iloc[0].to_dict()
            with st.spinner("大模型生成中……"):
                st.markdown(client.diagnose_user(user))
        if gen_copy:
            profile_map = {r["画像标签"]: r["画像描述"] for _, r in profiles.iterrows()}
            with st.spinner("大模型生成中……"):
                st.markdown(client.generate_marketing_copy(profile_map))

    st.caption("提示：将真实 API Key 填入侧边栏即可切换为真实大模型输出；"
               "密钥仅本次会话使用，不写入任何文件。")
