# Milvus向量库实现
from typing import List, Dict, Tuple

from langchain_community.vectorstores import Milvus
from langchain_core.documents import Document
from pymilvus import connections

from app.core import settings
from app.knowledge_base.vector_store.base import (
    VectorStoreService, score_threshold_process
)
from app.services.utils import get_Embeddings


class MilvusVSService(VectorStoreService):
    milvus: Milvus

    def do_init(self):
        """调用 _load_milvus，作 VectorStoreService 抽象方法 do_init 的实现"""
        self._load_milvus()

    def _load_milvus(self):
        """
        初始化 Milvus 连接与对象
        """
        # 从系统配置或环境变量中获取 Milvus 参数
        milvus_setting = settings.kb_settings.kbs_config.get("milvus")
        milvus_kwargs = settings.kb_settings.kbs_config.get("milvus_kwargs")
        connections.connect(alias="default", host=milvus_setting['host'], port=milvus_setting['port'])

        """Milvus 对象初始化与管理"""
        self.milvus = Milvus(
            collection_name=self.vs_name,
            embedding_function=get_Embeddings(self.embed_model),
            connection_args=milvus_setting,
            index_params=milvus_kwargs["index_params"],
            search_params=milvus_kwargs["search_params"],
            auto_id=True,  # 自动生成文档ID
        )

    @staticmethod
    def get_collection(milvus_name):
        """
        静态方法 get_collection 用于根据给定的 Milvus 集合名称获取对应的 Collection 对象
        """
        from pymilvus import Collection
        return Collection(milvus_name)

    def create_store(self) -> bool:
        """
        对于 Milvus，集合不存在时会自动创建，这里直接返回 True
        """
        return True

    def drop_store(self) -> bool:
        """
        删除 Milvus 集合（向量存储），释放资源
        """
        if self.milvus.col:
            self.milvus.col.release()
            self.milvus.col.drop()
        return True

    def clear_store(self) -> bool:
        """
        清空 Milvus 集合中的所有向量数据，重建集合
        """
        if self.milvus.col:
            self.drop_store()
            self.do_init()
        return True

    def add_docs(self, docs: List[Document], **kwargs) -> List[Dict]:
        """
        将文档添加到 Milvus 向量存储中。
        这里会对每个文档调用 embedding_function 得到向量后存储，
        返回每个文档对应的 ID 及部分元数据。
        """
        # 对文档的 metadata 做简单转字符串处理
        for doc in docs:
            for k, v in doc.metadata.items():
                doc.metadata[k] = str(v)
            # 元数据字端缺省处理
            for field in self.milvus.fields:
                doc.metadata.setdefault(field, "")
            """移除元数据中文本字段 (milvus._text_field) 向量字段 (milvus._vector_field)
            确保元数据仅包含与业务逻辑相关的辅助信息"""
            doc.metadata.pop(self.milvus.text_field, None)
            doc.metadata.pop(self.milvus.vector_field, None)
        ids = self.milvus.add_documents(docs)
        doc_infos = [{"id": doc_id, "metadata": doc.metadata} for doc_id, doc in zip(ids, docs)]
        return doc_infos

    def search_docs(self, query: str, top_k: int, score_threshold: float) -> List[Tuple[Document, float]]:
        """
        根据查询文本搜索向量存储
        使用 Milvus 的 similarity_search_with_score 方法进行向量检索，
        并利用 score_threshold_process 过滤低分结果。
        """
        docs_with_score = self.milvus.similarity_search_with_score(query, top_k=top_k)
        filtered_docs = score_threshold_process(score_threshold, top_k, docs_with_score)
        return filtered_docs

    def delete_docs(self, doc_ids: List[str]) -> bool:
        """
        根据文档 ID 删除 Milvus 向量存储中的对应记录。
        """
        if self.milvus.col:
            try:
                # 将文档 ID 转为整数（Milvus 中使用 auto_id=True 时，Milvus 默认生成 INT64 类型的主键）
                int_ids = [int(doc_id) for doc_id in doc_ids]
                self.milvus.col.delete(expr=f"pk in {int_ids}")
            except Exception as e:
                print(f"删除向量时出错: {e}")
                return False
        return True


# 示例：如何使用 MilvusVectorStore
if __name__ == "__main__":
    # 初始化 MilvusVectorStore，默认使用 get_default_embedding() 和配置中的参数
    store = MilvusVSService("example_collection")

    # 生成一个随机 512 维向量对应的文档（假设维度与配置 VECTOR_DIM 一致）
    random_text = "这是一段示例文本，用于生成向量。"
    doc = Document(page_content=random_text, metadata={"source": "example"})

    # 添加文档
    added = store.add_docs([doc])
    print("添加文档返回信息：", added)

    # 使用同一文本作为查询进行向量检索
    results = store.search_docs(random_text, top_k=3, score_threshold=0.5)
    print("搜索结果：", results)

    # 删除刚刚添加的文档（示例：假设返回的 ID 可用作删除）
    # if added:
    #     doc_ids = [str(info["id"]) for info in added]
    #     delete_status = store.delete_docs(doc_ids)
    #     print("删除状态：", delete_status)
