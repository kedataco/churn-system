"""全局配置：路径、随机种子、字体、特征定义。"""
from pathlib import Path

# ---------- 路径 ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
FIG_DIR = OUTPUT_DIR / "figures"
RESULT_DIR = OUTPUT_DIR / "results"
DATA_FILE = DATA_DIR / "user_info_screen.csv"

for _d in (FIG_DIR, RESULT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------- 可复现性 ----------
RANDOM_STATE = 42

# ---------- 中文字体（Windows 用 SimHei / Microsoft YaHei；macOS 用 Arial Unicode MS） ----------
CN_FONT = "SimHei"


def setup_cn_font():
    """设置 matplotlib 中文字体，避免中文乱码。"""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.rcParams["font.sans-serif"] = [CN_FONT, "Microsoft YaHei", "Arial Unicode MS"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return plt


# ---------- 特征定义 ----------
# 用户基础属性（非数值/暂不参与建模）
BASE_COLS = ["CUST_SEX", "CERT_AGE", "CONSTELLATION_DESC", "MANU_NAME", "MODEL_NAME", "OS_DESC"]

# 聚类特征（消费/通话/流量/在网）
CLUSTER_FEATURES = ["ACCT_FEE", "CALL_DURA", "TOTAL_FLUX", "INNET_MONTH"]

# 流失预测特征
PRED_FEATURES = [
    "ACCT_FEE", "CALL_DURA", "TOTAL_FLUX", "INNET_MONTH",
    "VIP_LVL", "CALL_DAYS", "CALLING_DAYS", "CALLED_DAYS",
]

TARGET = "IS_LOST"

# 衍生特征（特征工程产出）
DERIVED_FEATURES = ["CALL_PER_DAY", "FLUX_PER_DAY", "CALL_PER_CDR"]
