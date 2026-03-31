"""
模型工厂：统一构造 ChatModel 与 EmbeddingModel。

本项目选择 DashScope/通义模型：
- Chat：`ChatTongyi`（如 qwen3-max）
- Embedding：`DashScopeEmbeddings`（如 text-embedding-v4）

这样做的好处：
- 业务代码只依赖 `chat_model` / `embed_model` 两个对象，避免散落各处的初始化逻辑
- 模型名在 `config/rag.yml` 中配置，便于替换与对比实验
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional, Union

from langchain_community.chat_models.tongyi import BaseChatModel, ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.embeddings import Embeddings

from utils.config_handler import rag_conf


class BaseModelFactory(ABC): # ABC是抽象基类
    @abstractmethod # 抽象方法
    def generator(self) -> Optional[Embeddings | BaseChatModel]: # 生成器, Embeddings | BaseChatModel是可选的
        pass # 抽象方法


class ChatModelFactory(BaseModelFactory): # 聊天模型工厂
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        # 模型具体鉴权通常通过环境变量完成（例如 DASHSCOPE_API_KEY）  DASHSCOPE_API_KEY是通义模型的API密钥
        return ChatTongyi(model=rag_conf["chat_model_name"]) # 返回ChatTongyi模型


class EmbeddingsFactory(BaseModelFactory):  # 嵌入模型工厂
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return DashScopeEmbeddings(model=rag_conf["embedding_model_name"])


chat_model = ChatModelFactory().generator() # 返回ChatTongyi模型
embed_model = EmbeddingsFactory().generator() # 返回DashScopeEmbeddings模型
