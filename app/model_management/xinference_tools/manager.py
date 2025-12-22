import os
import logging

import pandas as pd
from xinference.client import Client
import xinference.model.llm as xf_llm
from xinference.model import embedding as xf_embedding
from xinference.model import image as xf_image
from xinference.model import rerank as xf_rerank
from xinference.model import audio as xf_audio
from xinference.constants import XINFERENCE_CACHE_DIR

from .constants import model_types
from app.core.logger import build_logger

# 设置日志记录
logger = build_logger(__name__)


# 定义支持的模型缓存类型
cache_methods = {
    "LLM": xf_llm.llm_family.cache,
    "embedding": xf_embedding.core.cache,
    "image": xf_image.core.cache,
    "rerank": xf_rerank.core.cache,
    "audio": xf_audio.core.cache,
}


def get_client(url: str):
    try:
        client = Client(url)
        logging.info(f"成功连接到 Xinference 服务：{url}")
        return client
    except Exception as e:
        logging.error(f"连接到 Xinference 服务失败：{e}")


def get_cache_dir(
        model_type: str,
        model_name: str,
        model_format: str = "",
        model_size: str = "",
):
    if model_type == "LLM":
        dir_name = f"{model_name}-{model_format}-{model_size}b"
    else:
        dir_name = f"{model_name}"
    cache_dir = os.path.join(XINFERENCE_CACHE_DIR, dir_name)
    logging.info(f"缓存目录为：{cache_dir}")
    return cache_dir


# 获取模型的元数据文件路径
def get_meta_path(
        model_type: str,
        cache_dir: str,
        model_format: str,
        model_hub: str = "huggingface",
        model_quant: str = "none",
):
    if model_type == "LLM":
        return xf_llm.llm_family._get_meta_path(
            cache_dir=cache_dir,
            model_format=model_format,
            model_hub=model_hub,
            quantization=model_quant,
        )
    else:
        return os.path.join(cache_dir, "__valid_download")


def list_running_models(client):
    """
    列出正在运行的模型
    :return:
    """
    try:
        models = client.list_models()
        columns = ["UID", "type", "name", "ability", "size", "quant", "max_tokens"]
        data = []
        for k, v in models.items():
            item = dict(
                UID=k,
                type=v["model_type"],
                name=v["model_name"],
            )
            if v["model_type"] == "LLM":
                item.update(
                    ability=v["model_ability"],
                    size=str(v["model_size_in_billions"]) + "B",
                    quant=v["quantization"],
                    max_tokens=v["context_length"],
                )
            elif v["model_type"] == "embedding":
                item.update(
                    max_tokens=v["max_tokens"],
                )
            data.append(item)
        df = pd.DataFrame(data, columns=columns)
        df.index += 1
        logging.info("成功获取当前运行的模型列表。")
        return df
    except Exception as e:
        logging.error(f"获取运行的模型列表失败：{e}")


def get_model_registrations(client):
    """
    获取所有支持的模型注册信息
    :return:
    """
    try:
        data = {}
        for model_type in model_types:
            data[model_type] = {}
            for m in client.list_model_registrations(model_type):
                data[model_type][m["model_name"]] = {"is_builtin": m["is_builtin"]}
                reg = client.get_model_registration(model_type, m["model_name"])
                data[model_type][m["model_name"]]["reg"] = reg
        logging.info(f"获取模型注册信息成功")
        return data
    except Exception as e:
        logging.error(f"获取模型注册信息失败：{e}")


def configure_model(model_type: str, model_name: str, cur_reg: dict):
    """
    模型处理的工厂方法，根据模型类型配置模型，返回当前模型规格和缓存目录。
    :param model_type: 选择模型类型
    :param model_name: 选择模型名称
    :param cur_reg: 当前选中模型注册信息
    :return: tuple: (cur_spec, cache_dir)
    """
    cur_spec = None
    model_format = None  # 模型格式
    model_size = None  # 模型大小
    model_quants = None  # 模型量化
    if model_type == "LLM":
        cur_family = xf_llm.LLMFamilyV1.parse_obj(cur_reg)  # 解析模型家族
        # 获取所有唯一的模型格式
        model_formats = []
        for spec in cur_reg["model_specs"]:
            if spec["model_format"] not in model_formats:
                model_formats.append(spec["model_format"])
        # print("\n model_formats: \n", model_formats)

        # 默认选择 "pytorch" 格式，如果存在
        default_index = model_formats.index("pytorch") if "pytorch" in model_formats else 0
        model_format = model_formats[default_index]  # cols.select-box

        # 获取所有的模型大小（以十亿为单位）
        model_sizes = []
        for spec in cur_reg["model_specs"]:
            if (spec["model_format"] == model_format
                    and spec["model_size_in_billions"] not in model_sizes):
                model_sizes.append(spec["model_size_in_billions"])
        model_size = model_sizes[0] if model_sizes else None  # cols.select-box

        # 获取对应格式和大小的量化选项
        model_quants = []
        for spec in cur_reg["model_specs"]:
            if spec["model_format"] == model_format and spec["model_size_in_billions"] == model_size:
                model_quants = spec["quantizations"]
                break
        # 模型量化 cols.select-box
        model_quant = "none" if "none" in model_quants else (model_quants[0] if model_quants else None)

        # 根据选择的格式和大小找到对应的模型规格
        for spec in cur_family.model_specs:
            if spec.model_format == model_format and spec.model_size_in_billions == model_size:
                cur_spec = spec
                break
        cache_dir = get_cache_dir(model_type, model_name, model_format, model_size)
    else:
        # 对于非 LLM 类型，直接解析规格并生成缓存目录
        parse_methods = {
            "embedding": xf_embedding.core.EmbeddingModelSpec.parse_obj,
            "image": xf_image.core.ImageModelFamilyV1.parse_obj,
            "rerank": xf_rerank.core.RerankModelSpec.parse_obj,
            "audio": xf_audio.core.AudioModelFamilyV1.parse_obj,
        }
        parse_method = parse_methods.get(model_type)
        if parse_method:
            cur_spec = parse_method(cur_reg)
            cache_dir = get_cache_dir(model_type, model_name)
        else:
            logging.error(f"不支持的模型类型: {model_type}")
            raise ValueError(f"Unsupported model type: {model_type}")
    return cur_spec, cache_dir


def main():
    xf_url = "http://192.168.1.51:9997"
    client = get_client(xf_url)
    # 当前运行的模型
    # run_models = list_running_models(client)
    # print("\n run_models: \n", run_models)

    regs = get_model_registrations(client)
    # 选择模型类别（LLM、embedding、image、rerank、audio）
    model_type = list(regs.keys())[0]  # cols.select-box
    # model_type = "embedding"
    # 获取该类别下的所有模型名称
    model_names = list(regs[model_type].keys())
    # print("\n model_names: \n", model_names)
    """ 
    LLM           glm4-chat:30  qwen2-instruct:77  qwen2.5:80
    embedding     bge-m3:10   m3e-base:21  jina-embedding-v2-base-en:18  jina-embedding-v2-base-zh:19
    """
    # 假设选择了第n个模型
    model_name = model_names[30]  # cols.select-box
    # 获取当前选中模型注册信息
    cur_reg = regs[model_type][model_name]["reg"]
    # print("\n cur_reg: \n", cur_reg)
    # 根据模型类型处理配置
    cur_spec, cache_dir = configure_model(model_type, model_name, cur_reg)  # , cols
    print("\n cur_spec: \n", cur_spec, "\n cache_dir: \n", cache_dir)
