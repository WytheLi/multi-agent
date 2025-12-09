#!/bin/env python3
# -*- encoding: utf-8 -*-
import os
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    model_config = SettingsConfigDict(env_file=(".env", "local.env"), case_sensitive=False)

    # LLM配置
    DEFAULT_LLM_PROVIDER: str = "tongyi"
    DEFAULT_LLM_MODEL: str = "qwen-plus"

    BAILIAN_API_KEY: Optional[str] = None
    AMAP_MAPS_API_KEY: Optional[str] = None
    DASHSCOPE_API_KEY: Optional[str] = None

    # 向量存储配置
    VECTOR_STORE_PATH: str = "couplet_faiss_index"
    EMBEDDING_MODEL: str = "text-embedding-v1"


settings = Settings()