from datetime import datetime
from typing import Optional

from pydantic import BaseModel


# class KnowledgeBaseModel(Base):
#     """
#     知识库模型
#     """


# 创建一个对应的 Pydantic 模型
class KnowledgeBaseSchema(BaseModel):
    id: int
    kb_name: str
    kb_info: Optional[str]
    vs_type: Optional[str]
    embed_model: Optional[str]
    file_count: Optional[int]
    create_time: Optional[datetime]

    class Config:
        from_attributes = True  # 确保可以从 ORM 实例进行验证
        """
        在 Pydantic 的模型配置中，class Config 中的 from_attributes = True 是一个关键配置选项，
        它的作用是允许 Pydantic 模型直接从 ORM（如 SQLAlchemy 的模型实例）的对象属性中提取数据并验证。
        """
