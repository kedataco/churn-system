"""命令行入口：一键运行全流程（无需 Web 界面）。

用法：
  python run_analysis.py              # 运行完整流水线并输出全部结果
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import run_all


def main():
    print("=" * 60)
    print("运营商用户行为分析与流失预测系统 - 全流程运行")
    print("=" * 60)
    r = run_all(verbose=True)
    print("=" * 60)
    print("运行完成。产物清单：")
    from src.config import FIG_DIR, RESULT_DIR
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  图: {p.name}")
    for p in sorted(RESULT_DIR.iterdir()):
        print(f"  结果: {p.name}")


if __name__ == "__main__":
    main()
