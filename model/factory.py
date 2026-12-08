import os
from abc import ABC, abstractmethod
from typing import Optional
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_deepseek import ChatDeepSeek
from utils.config_handler import rag_conf
from utils.path_tool import get_abs_path

from dotenv import load_dotenv

load_dotenv()
load_dotenv(get_abs_path("../.env"))


class BaseModelFactory(ABC):
    # 模型工厂抽象基类，定义统一的模型生成接口
    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        pass


class ChatModelFactory(BaseModelFactory):
    # 对话模型工厂：生成 DeepSeek 聊天模型
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return ChatDeepSeek(
            model=rag_conf["chat_model_name"],
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )


class EmbeddingsFactory(BaseModelFactory):
    # 向量模型工厂：生成 DashScope 文本嵌入模型
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return DashScopeEmbeddings(model=rag_conf["embedding_model_name"])

chat_model = ChatModelFactory().generator()
embed_model = EmbeddingsFactory().generator()