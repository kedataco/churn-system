"""大模型模块演示：用模块一的真实输出（画像表+模型指标+单用户）调用 LLMClient。

用法：
  python scripts/demo_llm.py                 # 模拟模式（无需密钥）
  python scripts/demo_llm.py deepseek        # 真实模式（需设置 DEEPSEEK_API_KEY）
"""
import json
import sys

sys.path.insert(0, ".")
import pandas as pd

from src.config import RESULT_DIR
from src.llm_client import LLMClient


def load_module1_outputs():
    """读取模块一（传统机器学习）导出的量化数据。"""
    profiles = pd.read_csv(RESULT_DIR / "cluster_profiles.csv", encoding="utf-8-sig")
    metrics = json.load(open(RESULT_DIR / "metrics.json", encoding="utf-8"))
    risk = pd.read_csv(RESULT_DIR / "high_risk_users.csv", encoding="utf-8-sig")

    summary = {
        "样本量": int(profiles["占比"].sum() / 100 * 100000),
        "四类用户画像": profiles[["画像标签", "画像描述", "占比"]].to_dict("records"),
        "模型对比": metrics,
    }
    top_user = risk.iloc[0].to_dict() if len(risk) else {}
    return summary, top_user, profiles


def main():
    provider = sys.argv[1] if len(sys.argv) > 1 else "mock"
    client = LLMClient(provider=provider)

    summary, top_user, profiles = load_module1_outputs()

    print("=" * 60)
    print("[1] 全局运营分析报告")
    print(client.generate_operation_report(summary))

    print("=" * 60)
    print("[2] 单用户流失风险诊断（风险清单第 1 条）")
    print(client.diagnose_user(top_user))

    print("=" * 60)
    print("[3] 分群营销文案")
    profile_map = {
        r["画像标签"]: r["画像描述"]
        for _, r in profiles.iterrows()
    }
    print(client.generate_marketing_copy(profile_map))


if __name__ == "__main__":
    main()
