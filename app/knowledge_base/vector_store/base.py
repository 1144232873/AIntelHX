import operator
from abc import ABC, abstractmethod
from enum import Enum
from typing import Tuple, List, Dict, Union

from langchain_core.documents import Document

from app.core import settings
from app.services.utils import (
    get_default_embedding,
    check_embed_model as _check_embed_model,
)


class VectorStoreType(Enum):
    """Supported的向量存储类型枚举"""
    # FAISS = "faiss"
    MILVUS = "milvus"
    DEFAULT = "default"
    ES = "es"
    # PG = "pg"

    @classmethod
    def list_supported_types(cls) -> list:
        """列出所有支持的类型"""
        return [member.value for member in cls]


class VectorStoreService(ABC):
    """向量库存储抽象基类,专注于向量存储和检索"""

    def __init__(
            self,
            vs_name: str,
            vs_info: str = None,
            embed_model: str = get_default_embedding(),
    ):
        self.vs_name = vs_name
        self.vs_info = vs_info
        self.embed_model = embed_model
        self.do_init()

    def __repr__(self) -> str:
        return f"{self.vs_name} @ {self.embed_model} : {self.vs_info}"

    @abstractmethod
    def do_init(self):
        """
        初始化向量存储的连接或配置
        """
        pass

    def check_embed_model(self) -> Tuple[bool, str]:
        """
        检查当前使用的 embedding 模型是否可用
        """
        return _check_embed_model(self.embed_model)

    @staticmethod
    def list_kbs_type():
        return list(settings.kb_settings.vector_store_config.keys())

    @abstractmethod
    def create_store(self) -> bool:
        """
        创建向量存储（例如创建集合或索引）
        返回 True 表示创建成功
        """
        pass

    @abstractmethod
    def drop_store(self) -> bool:
        """
        删除向量存储（例如删除集合或索引）
        返回 True 表示删除成功
        """
        pass

    @abstractmethod
    def clear_store(self) -> bool:
        """
        清空向量存储中的所有向量
        返回 True 表示操作成功
        """
        pass

    @abstractmethod
    def add_docs(self, docs: List[Document], **kwargs) -> List[Dict]:
        """
        向向量存储中添加文档，并返回每个文档对应的信息（例如生成的 ID 及相关元数据）
        """
        pass

    @abstractmethod
    def search_docs(
        self, query: str, top_k: int, score_threshold: float
    ) -> List[Tuple[Document, float]]:
        """
        根据查询文本搜索向量存储，返回一个 (Document, score) 列表
        score_threshold 用于过滤低相似度结果
        """
        pass

    @abstractmethod
    def delete_docs(self, doc_ids: List[str]) -> bool:
        """
        根据文档 ID 删除向量存储中的对应文档
        返回 True 表示删除成功
        """
        pass


class VectorStoreFactory:
    @staticmethod
    def get_service(
        vs_name: str,
        vs_type: Union[str, None] = None,
        embed_model: str = None,
        kb_info: str = None,
    ) -> VectorStoreService:
        """
        根据 vector_store_type 返回具体的 VectorStoreService 实现。
        :param vs_name: 向量存储的名称（例如用于标识集合或索引）
        :param vs_type: 向量存储类型，如 "faiss"、"milvus"、"es"、"chroma" 等。
                                  如果未指定，则使用默认类型（例如 "milvus"）。
        :param embed_model: 使用的 embedding 模型名称，默认由 get_default_embedding() 提供
        :param kb_info: 向量存储的额外信息，例如集合或索引的名称，用于标识向量存储
        :return: VectorStore 的子类实例
        """
        if isinstance(vs_type, str):
            vs_type = getattr(VectorStoreType, vs_type.upper())
        embed_model = embed_model or get_default_embedding()
        params = {
            "vs_name": vs_name,
            "embed_model": embed_model,
            "kb_info": kb_info,
        }

        if VectorStoreType.DEFAULT.value == vs_type:
            from backend.knowledge_base.vector_store.milvus_vs_service import (
                MilvusVSService,
            )
            return MilvusVSService(**params)
        elif VectorStoreType.MILVUS.value == vs_type:
            from backend.knowledge_base.vector_store.milvus_vs_service import (
                MilvusVSService,
            )
            return MilvusVSService(**params)
        elif VectorStoreType.ES.value == vs_type:
            from backend.knowledge_base.vector_store.elastic_vs_service import (
                ElasticVSService,
            )
            return ElasticVSService(**params)
        else:
            raise ValueError(f"不支持的向量存储类型: {vs_type}")

    @staticmethod
    def get_default() -> VectorStoreService:
        """返回默认的 VectorStore 实例"""
        return VectorStoreFactory.get_service("default", "milvus")


def score_threshold_process(score_threshold, k, docs):
    if score_threshold is not None:
        cmp = operator.le
        docs = [
            (doc, similarity)
            for doc, similarity in docs
            if cmp(similarity, score_threshold)
        ]
    return docs[:k]


if __name__ == '__main__':
    print("")
