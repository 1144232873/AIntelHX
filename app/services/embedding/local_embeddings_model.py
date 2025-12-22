from typing import List, Any, Dict, Union, Literal, Set, Sequence, Optional, Tuple
from pydantic import BaseModel, Field
from langchain_core.embeddings import Embeddings


class LocalEmbeddingsModel(BaseModel, Embeddings):
    """
    一个简化的嵌入模型类，仅用于获取文本向量.
    你需要提供一个 client 对象，该对象必须实现 create(input_text=[...], **params) 方法，
    返回的结果结构要求：response.data[0].embedding 为嵌入向量列表。
    """

    """基础连接参数"""
    client: Optional[Any] = Field(default=None, exclude=True)  # OpenAI 客户端实例，负责调用本地部署的嵌入服务
    async_client: Optional[Any] = Field(default=None, exclude=True)  # 异步 OpenAI 客户端实例
    model: str = "bge-m3"  # 使用的嵌入模型名称
    deployment: str = model  # 部署名称，默认与模型名称相同
    """嵌入相关参数"""
    embedding_ctx_length: int = 8191  # 单次嵌入的最大token数量，2的13次方
    allowed_special: Union[Literal["all"], Set[str]] = set()  # 允许的特殊字符
    disallowed_special: Union[Literal["all"], Set[str], Sequence[str]] = "all"  # 禁用的特殊字符
    chunk_size: int = 1000  # 批量嵌入时的每批次最大文本数量
    """扩展参数"""
    show_progress_bar: bool = False  # 是否显示进度条
    device: str = Field(default="auto", description="计算设备 (cpu/cuda/auto)")
    request_timeout: Union[float, Tuple[float, float], Any, None] = Field(
        default=None, alias="timeout"
    )  # 设置请求超时时间
    model_kwargs: Dict[str, Any] = Field(default_factory=dict)  # 其他模型参数

    def _invocation_params(self) -> Dict[str, Any]:
        """返回字典，包含模型名称、请求超时时间和模型的其他参数"""
        return {
            "model": self.model,
            "timeout": self.request_timeout,
            **self.model_kwargs,
        }

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """对一组文本进行嵌入，返回每个文本的向量表示。"""
        embeddings = []
        for text in texts:
            response = self.client.create(input_text=[text], **self._invocation_params())
            embeddings.append(response.data[0].embedding)
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """对单个查询文本进行嵌入，返回其向量表示。"""
        response = self.client.create(input_text=[text], **self._invocation_params())
        return response.data[0].embedding


# 示例：假设有一个 DummyClient 模拟本地嵌入服务返回结果
if __name__ == "__main__":
    class DummyClient:
        def create(self, input_text, **params):
            # 简单模拟：返回文本中每个字符的 Unicode 编码作为向量
            class Data:
                def __init__(self, embedding):
                    self.embedding = embedding

            class Response:
                def __init__(self, data):
                    self.data = data

            text = input_text[0]
            embedding = [float(ord(c)) for c in text]
            return Response([Data(embedding)])


    dummy_client = DummyClient()

    # 初始化嵌入模型实例
    embedding_model = LocalEmbeddingsModel(
        client=dummy_client,
        model="bge-m3",  # 这里替换为模型名称
        request_timeout=5.0,
    )

    # 获取单个查询文本的向量
    query_vec = embedding_model.embed_query("Hello, Milvus!")
    print("Query embedding:", query_vec)

    # 获取一组文档的向量
    docs = ["Hello, Milvus!", "This is a test."]
    docs_vecs = embedding_model.embed_documents(docs)
    print("Documents embeddings:", docs_vecs)
