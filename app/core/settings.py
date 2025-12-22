import os
import sys
from functools import cached_property
from pathlib import Path

import yaml
import typing as t
from pydantic import BaseModel, Field, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict

"""
负责加载和管理应用程序的所有配置。
整合了来自 .env.example 文件和 YAML 配置文件的设置，确保配置的集中管理和易于访问。
"""

# chatchat 项目根目录，必须通过环境变量设置。如未设置则自动使用backend目录。
default_chatchat_root = Path(__file__).resolve().parents[2]
CHATCHAT_ROOT = Path(os.environ.get("CHATCHAT_ROOT", default_chatchat_root)).resolve()

# 定义统一的 config/ 目录
CONFIG_DIR = CHATCHAT_ROOT / "config"
# 确保 config 目录存在
CONFIG_DIR.mkdir(parents=True, exist_ok=True)


# 定义环境变量配置
# env_config = SettingsConfigDict(
#     env_file=CONFIG_DIR / ".env",
#     env_file_encoding="utf-8",
#     case_sensitive=True
# )


class BasicSettings(BaseSettings):
    """
    Chainchat服务基本配置信息
    配置项修改后都需要重启服务器才能生效，服务运行期间请勿修改
    """

    @cached_property
    def PACKAGE_ROOT(self) -> Path:
        """代码根目录"""
        return Path(__file__).parent.parent

    @cached_property
    def DATA_PATH(self) -> Path:
        """用户数据根目录"""
        p = CHATCHAT_ROOT / "data"
        return p

    @cached_property
    def LOG_PATH(self) -> Path:
        """日志存储路径"""
        p = self.DATA_PATH / "logs"
        p.mkdir(parents=True, exist_ok=True)  # 确保日志目录存在
        return p

    @cached_property
    def BASE_TEMP_DIR(self) -> Path:
        """临时文件目录，用于文件对话、临时知识库对话等"""
        p = self.DATA_PATH / "temp"
        (p / "kb_files").mkdir(parents=True, exist_ok=True)
        return p

    version: str = "0.1.0"

    DEFAULT_BIND_HOST: str = Field(
        default_factory=lambda: "0.0.0.0" if sys.platform != "win32" else "127.0.0.1",
        description=(
            "各服务器默认绑定host。如改为'0.0.0.0'需要修改下方所有XX_SERVER的host。"
            "Windows 下 WEBUI 自动弹出浏览器时，如果地址为 '0.0.0.0' 是无法访问的，需要手动修改地址栏。"
        )
    )

    HTTPX_DEFAULT_TIMEOUT: float = Field(
        default=100.0,
        description="httpx 请求默认超时时间（秒）。出现超时错误，可以适当加大该值。")

    API_SERVER: dict = Field(
        default_factory=lambda: {
            "host": "0.0.0.0" if sys.platform != "win32" else "127.0.0.1",
            "port": 7861,
            "public_host": "127.0.0.1",
            "public_port": 7861
        },
        description="API 服务器地址。其中 public_host 用于生成云服务公网访问链接（如知识库文档链接）"
    )

    WEBUI_SERVER: dict = Field(
        default_factory=lambda: {
            "host": "0.0.0.0" if sys.platform != "win32" else "127.0.0.1",
            "port": 8501
        },
        description="WEBUI 服务器地址"
    )

    def __init__(self, **kwargs):
        yaml_path = CONFIG_DIR / "basic_settings.yaml"
        with open(yaml_path, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)
        super().__init__(**{**yaml_data, **kwargs})


class LoggingSettings(BaseSettings):
    enable_info: bool = Field(False, description="Enable INFO level logs")
    enable_warning: bool = Field(False, description="Enable WARNING level logs")
    enable_error: bool = Field(False, description="Enable ERROR level logs")

    def __init__(self, **kwargs):
        yaml_path = CONFIG_DIR / "backend_config.yaml"
        with open(yaml_path, "r", encoding="utf-8") as f:
            logging_data = yaml.safe_load(f).get("logging", {})
        super().__init__(**{**logging_data, **kwargs})


class KBSettings(BaseSettings):
    """知识库相关配置"""

    DEFAULT_KNOWLEDGE_BASE: str = "samples"
    """默认使用的知识库名称"""

    DEFAULT_VS_TYPE: t.Literal["milvus", "es"] = "milvus"
    """默认向量库/全文检索引擎类型，目前只考虑 milvus、es """

    CHUNK_SIZE: int = 500
    """知识库中单段文本长度"""

    OVERLAP_SIZE: int = 100
    """知识库中相邻文本重合长度"""

    KB_INFO: t.Dict[str, str] = {"samples": "关于本项目issue的解答"}
    """每个知识库的初始化介绍，用于在初始化知识库时显示和Agent调用。没写则没有介绍，不会被Agent调用。"""

    # 向量库配置
    vector_store_config: t.Dict[str, t.Dict] = {
        "faiss": {},
        "milvus": {
            "host": "127.0.0.1",
            "port": "19530",
            "user": "",
            "password": "",
            "secure": False
        },
        "milvus_kwargs": {
            "search_params": {
                "metric_type": "L2"
            },
            "index_params": {
                "metric_type": "L2",
                "index_type": "HNSW"
            }
        },
        "es": {
            "scheme": "http",
            "host": "127.0.0.1",
            "port": "9200",
            "index_name": "test_index",
            "user": "",
            "password": "",
            "verify_certs": True,
            "ca_certs": None,
            "client_cert": None,
            "client_key": None
        },
    }

    # 知识库范畴配置
    kbs_config: t.Dict[str, t.Dict] = {}

    EMBEDDING_KEYWORD_FILE: str = "embedding_keywords.txt"
    """Embedding模型定制词语的词表文件"""

    def __init__(self, **kwargs):
        yaml_path = CONFIG_DIR / "kb_settings.yaml"
        with open(yaml_path, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)
        super().__init__(**{**yaml_data, **kwargs})


class PlatformConfig(BaseModel):
    """模型加载平台配置"""

    platform_name: str = "xinference"
    """平台名称"""

    platform_type: t.Literal["xinference"] = "xinference"
    """平台类型，目前只考虑xinference"""

    api_base_url: str = "http://127.0.0.1:9997/v1"
    """openai api url"""

    auto_detect_model: bool = False
    """是否自动获取平台可用模型列表。设为 True 时下方不同模型类型可自动检测"""

    # llm_models: t.Union[t.Literal["auto"], t.List[str]] = []
    """该平台支持的大语言模型列表，auto_detect_model 设为 True 时自动检测"""

    # embed_models: t.Union[t.Literal["auto"], t.List[str]] = []
    """该平台支持的嵌入模型列表，auto_detect_model 设为 True 时自动检测"""


class ModelSettings(BaseSettings):
    """模型配置项"""

    DEFAULT_LLM_MODEL: str = "qwen2-instruct"
    """默认选用的 LLM 名称"""

    DEFAULT_EMBEDDING_MODEL: str = "bge-m3"
    """默认选用的 Embedding 名称"""

    MODEL_PLATFORMS: t.List[PlatformConfig] = [
            PlatformConfig(**{
                "platform_name": "xinference",
                "platform_type": "xinference",
                "api_base_url": "http://127.0.0.1:9997/v1",
                "auto_detect_model": True,
                "llm_models": [],
                "embed_models": [],
                "rerank_models": [],
            }),
        ]
    """模型平台配置"""


class MyBaseModel(BaseModel):
    """
    BaseModel学习用实例配置
    """

    my_test_config: SettingsConfigDict = ConfigDict(
        use_attribute_docstrings=True,
        extra="allow",
    )

    # class Config 不能和 ConfigDict 共用
    # class Config:
    #     min_str_length = 3  # 设置字符串最小长度
    #     str_strip_whitespace = True  # 去除字符串前后空格


class MySettings(BaseSettings):
    """
    BaseSettings学习用实例配置
    """

    my_settings_config: SettingsConfigDict = SettingsConfigDict(
        env_prefix="APP_",              # 环境变量前缀
        env_nested_delimiter="__",      # 嵌套配置的环境变量分隔符
        env_file=CONFIG_DIR / ".env",   # 环境变量文件
        env_file_encoding="utf-8",      # 指定编码
        extra="ignore"                  # 忽略额外的配置项，ignore/allow
    )

    # class Config 不能和 SettingsConfigDict 共用
    # class Config:
    #     env_file = ".env"  # 指定环境变量文件

    @classmethod
    def from_yaml(cls, config_path: str = CONFIG_DIR / "my_config.yaml") -> "MySettings":
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            logging_data = data.get("logging", {})
            return cls.model_validate(logging_data)
            # return cls.model_validate(data)

    def __init__(self, **kwargs):
        yaml_path = CONFIG_DIR / "my_config.yaml"
        with open(yaml_path, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)
        super().__init__(**{**yaml_data, **kwargs})


class SettingsContainer(BaseSettings):
    CHATCHAT_ROOT: Path = CHATCHAT_ROOT
    CONFIG_DIR: Path = CONFIG_DIR

    # 嵌套的配置类
    basic_settings: BasicSettings = BasicSettings()
    logging_settings: LoggingSettings = LoggingSettings()
    kb_settings: KBSettings = KBSettings()
    models_settings: ModelSettings = ModelSettings()


# 实例化 SettingsContainer 类，供全局使用
settings = SettingsContainer()
# Pydantic 的 BaseSettings 会在实例化时加载一次配置。
# 需要动态重载配置，可以重新实例化 Settings 类
