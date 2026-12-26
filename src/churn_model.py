"""流失预测建模：决策树 vs 随机森林、SMOTE 不平衡处理、评估与导出。

产出：
  - 模型对比表（原始 vs SMOTE）：准确率/精确率/召回率/F1/AUC
  - 混淆矩阵热力图、ROC 曲线、特征重要性图
  - 高流失风险用户清单 CSV、最优模型保存、评估指标 JSON
"""
import json
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score, roc_curve, auc)
from imblearn.over_sampling import SMOTE

from .config import (FIG_DIR, RESULT_DIR, PRED_FEATURES, TARGET, RANDOM_STATE, setup_cn_font)
from .preprocessing import standardize

setup_cn_font()


def _save(fig, name: str):
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[模型] 已保存: {name}")


def _metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "auc": round(auc(*roc_curve(y_true, y_prob)[:2]), 4),
    }


def prepare_data(df: pd.DataFrame):
    """构造特征与标签，7:3 分层划分，标准化。"""
    X = df[PRED_FEATURES].copy()
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y)
    X_train_s, scaler = standardize(X_train)
    X_test_s, _ = standardize(X_test, scaler)
    return X_train_s, X_test_s, y_train, y_test, X.columns.tolist(), scaler


def train_models(df: pd.DataFrame):
    """训练 决策树/随机森林 的原始与 SMOTE 版本，输出评估与图表。"""
    X_train, X_test, y_train, y_test, feat_names, scaler = prepare_data(df)

    models = {
        "决策树": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "随机森林": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    }

    # 原始（不平衡）训练
    report = {}
    fitted = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = clf.predict(X_test)
        report[f"{name}(原始)"] = _metrics(y_test, y_pred, y_prob)
        fitted[name] = clf

    # SMOTE 平衡后训练
    smote = SMOTE(random_state=RANDOM_STATE)
    Xr, yr = smote.fit_resample(X_train, y_train)
    for name, clf in models.items():
        clf2 = clf.__class__(**clf.get_params())
        clf2.fit(Xr, yr)
        y_prob = clf2.predict_proba(X_test)[:, 1]
        y_pred = clf2.predict(X_test)
        report[f"{name}(SMOTE)"] = _metrics(y_test, y_pred, y_prob)
        fitted[f"{name}(SMOTE)"] = clf2

    # 对比表
    cmp = pd.DataFrame(report).T
    print("\n模型评估对比:")
    print(cmp.to_string())

    # 混淆矩阵热力图（随机森林原始）
    rf = fitted["随机森林"]
    y_pred = rf.predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d",
                cmap="Blues", xticklabels=["非流失", "流失"],
                yticklabels=["非流失", "流失"], ax=ax)
    ax.set_title("随机森林混淆矩阵（原始数据）")
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    _save(fig, "confusion_matrix.png")

    # ROC 曲线（随机森林 原始 vs SMOTE）
    fig, ax = plt.subplots(figsize=(7, 6))
    for key in ("随机森林", "随机森林(SMOTE)"):
        clf = fitted[key]
        y_prob = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{key} (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC 曲线对比")
    ax.legend(loc="lower right")
    _save(fig, "roc_curve.png")

    # 特征重要性（随机森林 SMOTE）
    rf_s = fitted["随机森林(SMOTE)"]
    imp = pd.DataFrame({"Feature": feat_names, "Importance": rf_s.feature_importances_})
    imp = imp.sort_values("Importance", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x="Importance", y="Feature", data=imp, palette="viridis", ax=ax)
    ax.set_title("特征重要性（随机森林 + SMOTE）")
    _save(fig, "feature_importance.png")

    # 导出
    cmp.to_csv(RESULT_DIR / "model_comparison.csv", encoding="utf-8-sig")
    joblib.dump(rf_s, RESULT_DIR / "best_model_random_forest.joblib")
    with open(RESULT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[模型] 对比表/模型/指标已导出到 {RESULT_DIR}")

    return cmp, fitted, (X_test, y_test), feat_names, scaler


def export_risk_list(df: pd.DataFrame, model, scaler, top_n: int = 500,
                     cluster_col: str = "CLUSTER_DESC") -> pd.DataFrame:
    """导出高流失风险用户清单（按预测概率降序）。"""
    from .preprocessing import standardize

    X = df[PRED_FEATURES]
    Xs, _ = standardize(X, scaler)
    prob = model.predict_proba(Xs)[:, 1]
    out = pd.DataFrame({
        "USER_ID": df["USER_ID"],
        "流失概率": prob.round(4),
        "风险等级": pd.cut(prob, bins=[0, 0.3, 0.6, 1.0], labels=["低", "中", "高"]),
        "群组": df.get(cluster_col, ""),
        "月消费(元)": df["ACCT_FEE"],
        "在网时长(月)": df["INNET_MONTH"],
    }).sort_values("流失概率", ascending=False)
    out.head(top_n).to_csv(RESULT_DIR / "high_risk_users.csv", index=False, encoding="utf-8-sig")
    print(f"[模型] 高流失风险用户清单已导出前 {top_n} 条: {RESULT_DIR / 'high_risk_users.csv'}")
    return out
