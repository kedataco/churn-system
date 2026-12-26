"""大模型 API 调用模块（独立封装、模块化解耦）。

设计要点：
  - 独立请求类 LLMClient，仅接收传统机器学习模块输出的量化数据/画像/指标；
  - 密钥管理：从环境变量读取（不硬编码），支持 DeepSeek / 豆包 / 通义千问；
  - 请求超时捕获 + 异常重试机制；
  - 双模式：provider="mock" 时使用模板生成（无密钥可跑通全流程）；
            provider="deepseek|doubao|qwen" 时走真实 OpenAI 兼容接口。
"""
import json
import os
import time
from typing import Dict, List, Optional

import requests

# ---------- 提供商配置（OpenAI 兼容接口） ----------
PROVIDERS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "doubao": {
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "",  # 火山方舟接入点 ID，通过环境变量 DOUBAO_MODEL 指定
        "env_key": "DOUBAO_API_KEY",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "env_key": "QWEN_API_KEY",
    },
}


class LLMClient:
    """通用大模型请求类。"""

    def __init__(self, provider: str = "deepseek", api_key: Optional[str] = None,
                 base_url: Optional[str] = None, model: Optional[str] = None,
                 timeout: int = 30, max_retries: int = 3, temperature: float = 0.7):
        self.provider = provider.lower()
        if self.provider == "mock":
            return  # 模拟模式：无需任何配置

        if self.provider not in PROVIDERS:
            raise ValueError(f"不支持的 provider: {provider}，可选 {list(PROVIDERS)}")
        cfg = PROVIDERS[self.provider]
        self.api_key = api_key or os.environ.get(cfg["env_key"], "")
        self.base_url = base_url or cfg["base_url"]
        self.model = model or os.environ.get("LLM_MODEL", "") or cfg["model"]
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature

        if not self.api_key:
            raise RuntimeError(
                f"未找到 {cfg['env_key']} 环境变量/密钥。可设置环境变量后重试，"
                f"或使用 provider='mock' 以模拟模式运行。")

    # ---------- 底层对话 ----------
    def chat(self, messages: List[Dict[str, str]]) -> str:
        """发送对话请求（带超时与重试）。"""
        if self.provider == "mock":
            return self._mock_reply(messages)

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json"}

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
                if resp.status_code == 200:
                    return resp.json()["choices"][0]["message"]["content"].strip()
                # 429 限流/5xx 服务端错误：退避重试
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"API 错误 HTTP {resp.status_code}: {resp.text[:300]}")
            except requests.exceptions.Timeout as e:
                last_err = f"请求超时: {e}"
                time.sleep(2 ** attempt)
            except requests.exceptions.RequestException as e:
                last_err = f"网络异常: {e}"
                time.sleep(2 ** attempt)
        raise RuntimeError(f"重试 {self.max_retries} 次后仍失败: {last_err}")

    # ---------- 模拟模式（模板化，保证无密钥可跑通） ----------
    def _mock_reply(self, messages: List[Dict[str, str]]) -> str:
        # 用最后一条 user 消息的开头做关键词判断，返回结构化模板文本
        text = messages[-1]["content"] if messages else ""
        if "单用户" in text or "诊断" in text:
            return self._mock_diagnosis(text)
        if "营销" in text or "文案" in text:
            return self._mock_marketing(text)
        return self._mock_report(text)

    def _mock_diagnosis(self, text: str) -> str:
        prob, cluster, fee = "0.40", "低价值用户", "90"
        for line in text.splitlines():
            if line.startswith("流失概率:"):
                prob = line.split(":", 1)[1].strip()
            if line.startswith("群组:"):
                cluster = line.split(":", 1)[1].strip()
            if line.startswith("月消费:"):
                fee = line.split(":", 1)[1].strip()
        return (f"【单用户流失风险诊断（模拟输出）】\n"
                f"该用户预测流失概率为 {prob}，属于「{cluster}」群体，月消费 {fee} 元。\n"
                f"主要诱因：消费偏低、活跃度不足；建议推送低门槛流量包、充值优惠并适当升级套餐，"
                f"以提升使用频次与留存意愿。")

    def _mock_marketing(self, text: str) -> str:
        return ("【分群营销文案（模拟输出）】\n"
                "高价值用户：尊贵的VIP用户，为您专属升级5G畅享套餐，额外赠送20GB国内流量，感谢您的长期支持！\n"
                "中等价值用户：您本月消费已达升档门槛，升级套餐每月仅需+10元，即可享受双倍流量与通话时长！\n"
                "潜在价值用户：尊敬的老用户，感谢您多年的陪伴！现为您定制专属回馈套餐，月费不变、流量翻倍！\n"
                "低价值用户：超值流量包限时特惠，9.9元享10GB流量，让您随时随地畅享网络！")

    def _mock_report(self, text: str) -> str:
        return ("【电信运营智能分析报告（模拟输出）】\n"
                "1. 用户整体特征：中青年男性用户为主，消费与VIP等级正相关；\n"
                "2. 分群策略：高价值用户重点维护，潜在价值用户（在网久、消费低）最具挖掘潜力；\n"
                "3. 流失模型：随机森林+SMOTE 有效提升流失用户召回率，AUC 约 0.89，模型可支撑风险预警。\n"
                "（以上为模拟模式生成，接入真实 API 后由大模型输出。）")

    # ---------- Prompt 工程：三类业务生成 ----------
    def generate_operation_report(self, summary: dict) -> str:
        """全局运营分析报告：全量统计 + 四类画像 + 模型指标。"""
        prompt = (
            "你是一名电信行业运营分析专家。请基于以下量化数据，输出一份专业的运营分析报告，"
            "包括：1)用户整体行为特征解读；2)四类用户群体的差异化运营建议；3)流失预测模型性能评估与业务启示。\n"
            "量化数据如下：\n"
            f"{json.dumps(summary, ensure_ascii=False, indent=2)}\n"
            "请分条输出，语言简洁专业。"
        )
        return self.chat([{"role": "user", "content": prompt}])

    def diagnose_user(self, user: dict) -> str:
        """单用户流失风险诊断：单用户特征 + 群组 + 预测概率。"""
        prompt = (
            "你是电信客户运营专家。请对以下单个用户进行流失风险诊断："
            "定位流失核心诱因、评估当前价值、给出针对性挽留建议（如套餐调整、优惠推送、服务升级）。\n"
            "用户数据：\n"
            f"{json.dumps(user, ensure_ascii=False, indent=2)}\n"
            "请分条输出。"
        )
        return self.chat([{"role": "user", "content": prompt}])

    def generate_marketing_copy(self, profiles: dict) -> str:
        """分群智能营销文案：按四类画像差异化生成。"""
        prompt = (
            "你是电信营销文案专家。请根据以下四类用户群体的画像特征，分别生成一段简短、有吸引力的"
            "营销短信/推送文案（每类一段，注明面向群体）。\n"
            f"画像数据：\n{json.dumps(profiles, ensure_ascii=False, indent=2)}"
        )
        return self.chat([{"role": "user", "content": prompt}])
