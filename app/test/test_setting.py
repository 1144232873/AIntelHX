from backend.core.settings import settings

# 实例化配置
bs = settings.basic_settings
log = settings.logging_settings
kb = settings.kb_settings
model = settings.models_settings
# 访问配置项
# print("CHATCHAT_ROOT:\t", settings.CHATCHAT_ROOT)
# print("CONFIG_DIR:\t", settings.CONFIG_DIR)
# print("PACKAGE_ROOT:\t", bs.PACKAGE_ROOT)
# print("DATA_PATH:\t", bs.DATA_PATH)
# print("LOG_PATH:\t", bs.LOG_PATH)
# print("BASE_TEMP_DIR:\t", bs.BASE_TEMP_DIR)

# print("HTTPX_DEFAULT_TIMEOUT:\t", bs.HTTPX_DEFAULT_TIMEOUT)
# print("DEFAULT_BIND_HOST:\t", bs.DEFAULT_BIND_HOST)
# print("API_SERVER:\t", bs.API_SERVER)
# print("WEBUI_SERVER:\t", bs.WEBUI_SERVER)

# print("enable_info:\t", log.enable_info)
# print("enable_warning:\t", log.enable_warning)
# print("enable_error:\t", log.enable_error)

# settings.kb_settings.kbs_config.get("milvus"),
print("model:\t", kb.kbs_config.get("milvus"))
print("model:\t", model.MODEL_PLATFORMS)
