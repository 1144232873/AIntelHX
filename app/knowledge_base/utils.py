import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.core import settings, build_logger

logger = build_logger(__name__)


def get_kb_path(knowledge_base_name: str):
    return os.path.join(settings.basic_settings.KB_ROOT_PATH, knowledge_base_name)


def get_doc_path(knowledge_base_name: str):
    return os.path.join(get_kb_path(knowledge_base_name), "content")


class SimpleKnowledgeFile:
    """
    简化版知识库文件处理类，仅支持PDF文件
    """

    def __init__(self, filename: str, knowledge_base_name: str):
        self.kb_name = knowledge_base_name
        self.filename = str(Path(filename).as_posix())
        self.ext = Path(filename).suffix.lower()

        if self.ext != '.pdf':
            raise ValueError(f"仅支持PDF文件格式，当前文件: {self.filename}")

        self.filepath = Path(knowledge_base_name) / filename

    def file2docs(self) -> List[Document]:
        """
        将PDF文件转换为文档对象
        """
        loader = PyPDFLoader(str(self.filepath))
        return loader.load()

    def docs2texts(
            self,
            docs: List[Document],
            chunk_size: int = 500,
            chunk_overlap: int = 50,
    ) -> List[Document]:
        """
        将文档对象切分成更小的文本片段
        """
        if not docs:
            return []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return text_splitter.split_documents(docs)

    def file2text(self, chunk_size: int = 500, chunk_overlap: int = 50) -> List[Document]:
        """
        将PDF文件直接转换为切分后的文本片段
        """
        docs = self.file2docs()
        return self.docs2texts(docs, chunk_size, chunk_overlap)

    def file_exist(self) -> bool:
        """检查文件是否存在"""
        return self.filepath.exists()
