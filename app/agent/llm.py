"""
大模型初始化模块

负责从 .env 中读取模型配置，并创建项目统一复用的模型对象
后续主智能体和子智能体都从这里导入 model，避免在多个文件里重复加载环境变量
"""

import os

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model

# find_dotenv 会从当前目录向上查找 .env，适合脚本和 Web 服务从不同入口启动的场景
load_dotenv(find_dotenv())

# [v0 原实现保留]
# model = init_chat_model(
#     model=os.getenv("LLM_QWEN_MAX"),
#     model_provider="openai",
# )
#
# v2：显式设置超时和重试。
# 本地实测 glm-4.7-flash 在免费额度下限流/超时，默认改用 glm-4.5-flash；
# 仍然通过 `.env` 的 LLM_QWEN_MAX 控制，方便面试时切换模型做对比。
model = init_chat_model(
    model=os.getenv("LLM_QWEN_MAX"),
    model_provider="openai",
    timeout=120,
    max_retries=4,
)
