"""一键全流程：加载 → 清洗 → 特征工程 → EDA → 聚类 → 流失预测 → 风险清单。"""
import json

import pandas as pd

from .data_loader import load_raw_data
from .preprocessing import clean_data, feature_engineering
from .eda import plot_eda
from .clustering import elbow_method, cluster_users
from .churn_model import train_models, export_risk_list
from .config import CLUSTER_FEATURES, RESULT_DIR


class PipelineResult:
    """承载全流程产物，供论文生成与 Streamlit 复用。"""
    def __init__(self):
        self.df = None            # 清洗+特征工程后的 DataFrame
        self.clustered = None     # 含 CLUSTER/CLUSTER_DESC 的 DataFrame
        self.cmp = None           # 模型对比表
        self.models = None        # {名称: 模型}
        self.test = None          # (X_test, y_test)
        self.feat_names = None
        self.scaler = None
        self.risk = None          # 风险清单


def run_all(verbose: bool = True) -> PipelineResult:
    r = PipelineResult()

    # 1) 加载
    df = load_raw_data(verbose=verbose)
    # 2) 清洗 + 特征工程
    df = clean_data(df)
    df = feature_engineering(df)
    r.df = df
    print(f"[流水线] 清洗后样本量: {len(df)}")

    # 3) EDA
    plot_eda(df)

    # 4) 聚类（肘部 + 分群 + 画像）
    elbow_method(df, CLUSTER_FEATURES)
    df_cl = cluster_users(df, n_clusters=4)
    r.clustered = df_cl

    # 5) 流失预测（决策树/随机森林 × 原始/SMOTE）
    cmp, fitted, test, feat_names, scaler = train_models(df_cl)
    r.cmp, r.models, r.test, r.feat_names, r.scaler = cmp, fitted, test, feat_names, scaler

    # 6) 风险清单（用 SMOTE 随机森林）
    r.risk = export_risk_list(df_cl, fitted["随机森林(SMOTE)"], scaler, top_n=500)

    # 7) 写 meta.json：供 Web 界面"只读模式"直接读取，避免重启后重复计算
    meta = {
        "cleaned_rows": int(len(df_cl)),
        "lost_rate": float(df_cl["IS_LOST"].mean()),
        "updated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (RESULT_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[流水线] 元数据已写入: {RESULT_DIR / 'meta.json'}")
    return r


if __name__ == "__main__":
    result = run_all()
    print("\n========== 全流程完成 ==========")
    print("图表目录: output/figures")
    print("结果目录: output/results")
