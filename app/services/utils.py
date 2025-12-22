from typing import Optional, Literal, Dict, List, Tuple
from urllib.parse import urlparse

import requests

from app.core import settings, build_logger
from app.services.embedding.local_embeddings_model import LocalEmbeddingsModel

logger = build_logger(__name__)


def get_default_embedding():
    """
    获取默认的 embedding 模型
    如果默认模型不可用，则返回第一个可用的模型
    """
    available_embeddings = list(get_config_models(model_type="embed").keys())
    if settings.models_settings.DEFAULT_EMBEDDING_MODEL in available_embeddings:
        return settings.models_settings.DEFAULT_EMBEDDING_MODEL
    else:
        logger.warning(f"default embedding model {settings.models_settings.DEFAULT_EMBEDDING_MODEL} is not found in "
                       f"available embeddings, using {available_embeddings[0]} instead")
        return available_embeddings[0]


def get_base_url(url):
    parsed_url = urlparse(url)  # 解析url
    base_url = '{uri.scheme}://{uri.netloc}/'.format(uri=parsed_url)  # 格式化基础url
    return base_url.rstrip('/')


def get_config_platforms() -> Dict[str, Dict]:
    """
    获取配置的模型平台，会将 pydantic model 转换为字典。
    """
    platforms = [m.model_dump() for m in settings.models_settings.MODEL_PLATFORMS]
    return {m["platform_name"]: m for m in platforms}


# from memoization import cached
# @cached(max_size=10, ttl=60, algorithm=CachingAlgorithmFlag.LRU)
def detect_xf_models(xf_url: str) -> Dict[str, List[str]]:
    """
    use cache for xinference model detecting to avoid:
    - too many requests in short intervals
    - multiple requests to one platform for every model
    the cache will be invalidated after one minute
    """
    xf_model_type_maps = {
        "llm_models": lambda xf_llm_models: [k for k, v in xf_models.items()
                                             if "LLM" == v["model_type"]
                                             and "vision" not in v["model_ability"]],
        "embed_models": lambda xf_embed_models: [k for k, v in xf_models.items()
                                                 if "embedding" == v["model_type"]],
        "rerank_models": lambda xf_rerank_models: [k for k, v in xf_models.items()
                                                   if "rerank" == v["model_type"]],
    }
    models = {}
    try:
        from xinference_client import RESTfulClient as Client
        xf_client = Client(xf_url)
        xf_models = xf_client.list_models()
        for model_type, filter_model in xf_model_type_maps.items():
            models[model_type] = filter_model(xf_models)
    except ImportError:
        logger.warning('auto_detect_model needs xinference-client installed. '
                       'Please try "pip install xinference-client". ')
        return models  # 避免 Client 变量未定义的问题直接返回，避免后续错误
    except requests.exceptions.ConnectionError:
        logger.warning(f"cannot connect to xinference host: {xf_url}, please check your configuration.")
    except Exception as e:
        logger.warning(f"error when connect to xinference server({xf_url}): {e}")
    return models


def get_config_models(
        model_name: str = None,  # 具体模型名称
        model_type: Optional[Literal["llm", "embed", "rerank"]] = None,  # 模型类型
        platform_name: str = None,  # 平台名称
) -> Dict[str, Dict]:  # 返回模型配置字典
    """获取配置的模型列表"""
    result = {}
    # 1. 确定要查询的模型类型
    if model_type is None:
        model_types = [
            "llm_models",
            "embed_models",
            "rerank_models",
        ]
    else:
        model_types = [f"{model_type}_models"]

    # 2. 遍历平台配置
    for platform in list(get_config_platforms().values()):
        # 检查平台名称
        if platform_name and platform_name != platform.get("platform_name"):
            continue

        # 3. 处理自动检测模型
        if platform.get("auto_detect_model"):
            if platform.get("platform_type") == "xinference":  # 只有xinference支持
                xf_url = get_base_url(platform.get("api_base_url"))
                xf_models = detect_xf_models(xf_url)
                # ... 处理检测到的模型
                for m_type in model_types:
                    platform[m_type] = xf_models.get(m_type, [])

        # 4. 收集模型信息
        for m_type in model_types:
            models = platform.get(m_type, [])
            if models == "auto":
                continue
            elif not models:
                continue

            # 5. 构建模型配置
            for m_name in models:
                if model_name is None or model_name == m_name:
                    result[m_name] = {
                        "platform_name": platform.get("platform_name"),
                        "platform_type": platform.get("platform_type"),
                        "model_type": m_type.split("_")[0],
                        "model_name": m_name,
                        "api_base_url": platform.get("api_base_url"),
                        "api_key": platform.get("api_key"),
                        "api_proxy": platform.get("api_proxy"),
                    }
    return result


def get_Embeddings(
        embed_model: str = None,
):
    """获取指定嵌入模型的 Embeddings 实例，暂只考虑实现本地部署的模型（OllamaEmbeddings、OpenAIEmbeddings等不考虑）"""
    embed_model = embed_model or get_default_embedding()
    # model_info = get_config_models(model_name=embed_model)
    params = dict(model=embed_model)
    """仅且使用本地封装的API地址和空API密钥"""
    params.update(
        openai_api_base=f"{api_address()}/v1",
        openai_api_key="EMPTY",
    )
    return LocalEmbeddingsModel(**params)


def check_embed_model(embed_model: str = None) -> Tuple[bool, str]:
    """
    check weather embed_model access_able, use default embed model if None
    """
    embed_model = embed_model or get_default_embedding()
    embeddings = get_Embeddings(embed_model=embed_model)
    try:
        embeddings.embed_query("this is a test")
        return True, ""
    except Exception as e:
        msg = f"failed to access embed model '{embed_model}': {e}"
        logger.error(msg)
        return False, msg


def api_address(is_public: bool = False) -> str:
    """
    允许用户在 basic_settings.API_SERVER 中配置 public_host, public_port
    以便使用生成正确的公网 API 地址（如文档下载链接、本地模型访问地址）
    """

    server = settings.basic_settings.API_SERVER
    if is_public:
        host = server.get("public_host", "127.0.0.1")
        port = server.get("public_port", "7861")
    else:
        host = server.get("host", "127.0.0.1")
        port = server.get("port", "7861")
        if host == "0.0.0.0":
            host = "127.0.0.1"
    return f"https://{host}:{port}"
    # return f"http://{host}:{port}"


if __name__ == '__main__':
    config_models = get_config_models(model_type="embed")
    print(config_models)
    # embed_models = get_default_embedding()
    # print(embed_models)

    emb = get_Embeddings("bge-m3")
    print(emb.model)
