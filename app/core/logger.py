# backend/core/logger.py

import logging
import logging.config
from app.core import settings


class LevelFilter(logging.Filter):
    """
    自定义日志过滤器，根据 settings.logging 配置决定是否允许特定等级的日志通过。
    """

    def filter(self, record):
        if record.levelno == logging.INFO and not settings.logging_settings.enable_info:
            return False
        if record.levelno == logging.WARNING and not settings.logging_settings.enable_warning:
            return False
        if record.levelno == logging.ERROR and not settings.logging_settings.enable_error:
            return False
        return True


def setup_logging():
    log_dir = settings.basic_settings.LOG_PATH
    log_dir.mkdir(parents=True, exist_ok=True)  # 确保日志目录存在
    log_file = log_dir / 'backend_error.log'

    """
    配置并初始化日志系统。
    """
    # 定义日志配置字典
    log_config = {
        'version': 1,
        'disable_existing_loggers': False,  # 保留现有的日志记录器配置
        'filters': {
            'level_filter': {
                '()': LevelFilter,  # 使用自定义的 LevelFilter 过滤器
            }
        },
        'formatters': {
            'standard': {
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            },
        },
        'handlers': {
            'console': {
                'class': 'logging.StreamHandler',  # 输出到控制台
                'level': 'INFO',  # 处理 INFO 及以上级别的日志
                'formatter': 'standard',  # 使用标准格式器
                'filters': ['level_filter'],  # 应用自定义过滤器
            },
            'file': {
                'class': 'logging.handlers.TimedRotatingFileHandler',  # 使用 TimedRotatingFileHandler
                'level': 'ERROR',  # 处理 ERROR 及以上级别的日志
                'formatter': 'standard',
                'filename': str(log_file),  # 使用配置中的日志文件路径
                'when': 'midnight',  # 按天滚动
                'backupCount': 7,  # 保留最近7天的日志
                'encoding': 'utf-8',
                'filters': ['level_filter'],
            },
        },
        'loggers': {
            '': {  # root logger，适用于所有未明确指定的记录器
                'handlers': ['console', 'file'],  # 使用控制台和文件处理器
                'level': 'INFO',  # 设置日志级别为 INFO
                'propagate': True  # 允许日志消息传递到父记录器
            },
        }
    }

    # 应用日志配置
    logging.config.dictConfig(log_config)


def build_logger(name: str) -> logging.Logger:
    """
    获取配置好的日志记录器。

    :param name: 日志记录器的名称
    :return: 配置好的日志记录器
    """
    return logging.getLogger(name)


# 初始化日志配置
setup_logging()
