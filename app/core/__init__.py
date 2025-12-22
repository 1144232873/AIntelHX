# 项目的核心模块，为整个后端应用提供支持

from .settings import settings
from .logger import build_logger

__all__ = ["settings", "build_logger"]
