from typing import List, Tuple, Dict

from langchain_core.documents import Document

from app.knowledge_base.vector_store.base import VectorStoreService


class ElasticVSService(VectorStoreService):
    def do_init(self):
        pass

    def create_store(self) -> bool:
        pass

    def drop_store(self) -> bool:
        pass

    def clear_store(self) -> bool:
        pass

    def add_docs(self, docs: List[Document], **kwargs) -> List[Dict]:
        pass

    def search_docs(self, query: str, top_k: int, score_threshold: float) -> List[Tuple[Document, float]]:
        pass

    def delete_docs(self, doc_ids: List[str]) -> bool:
        pass
