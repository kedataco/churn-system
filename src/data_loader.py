"""数据加载：读取固定数据集 user_info_screen.csv（GBK 编码），输出数据概览。"""
import pandas as pd

from .config import DATA_FILE


def load_raw_data(verbose: bool = True) -> pd.DataFrame:
    """读取原始数据集。固定使用 user_info_screen.csv，不更换、不生成模拟数据。"""
    df = pd.read_csv(DATA_FILE, encoding="gbk")
    if verbose:
        _describe(df)
    return df


def _describe(df: pd.DataFrame) -> None:
    print("数据基本信息:")
    print(df.info())
    print("\n数据前5行:")
    print(df.head())
    print("\n数据描述性统计:")
    print(df.describe())
    lost_rate = df["IS_LOST"].mean()
    print(f"\n流失率: {lost_rate:.4f} ({lost_rate*100:.2f}%)")
