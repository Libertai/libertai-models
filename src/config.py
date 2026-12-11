import json
import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel


class TextModelConfig(BaseModel):
    type: Literal["text"] = "text"
    id: str
    url: str
    allowed_paths: list[str]


class ImageModelConfig(BaseModel):
    type: Literal["image"] = "image"
    id: str
    local_path: str
    allowed_paths: list[str]


class ImageEditModelConfig(BaseModel):
    type: Literal["image-edit"] = "image-edit"
    id: str
    local_path: str
    allowed_paths: list[str]


class EmbeddingModelConfig(BaseModel):
    type: Literal["embedding"] = "embedding"
    id: str
    url: str
    allowed_paths: list[str]


class AudioModelConfig(BaseModel):
    type: Literal["audio"] = "audio"
    id: str
    local_path: str
    allowed_paths: list[str]
    default_voice: str
    lang_code: str = "a"


ModelConfig = (
    TextModelConfig | ImageModelConfig | ImageEditModelConfig | EmbeddingModelConfig | AudioModelConfig
)


class _Config:
    BACKEND_URL: str
    MODEL_CONFIGS: dict[str, ModelConfig]
    API_PUBLIC_KEY: str
    # Models whose vLLM runs with --scheduling-policy priority. Only these get a
    # per-key `priority` injected: vLLM's default fcfs policy may reject a non-zero one.
    PRIORITY_SCHEDULING_MODELS: set[str]

    def __init__(self):
        load_dotenv()

        self.BACKEND_URL = os.getenv("BACKEND_URL")
        self.API_PUBLIC_KEY = os.getenv("API_PUBLIC_KEY")
        self.PRIORITY_SCHEDULING_MODELS = {
            name.strip() for name in os.getenv("PRIORITY_SCHEDULING_MODELS", "").split(",") if name.strip()
        }

        # Load model configurations from model names in environment variable
        model_names = os.getenv("MODELS", "").split(",")
        self.MODEL_CONFIGS = {}

        for model_name in model_names:
            model_name = model_name.strip()
            if not model_name:
                continue

            model_config_path = f"./data/{model_name}.json"

            try:
                with open(model_config_path) as f:
                    model_data = json.load(f)
                # Pydantic will automatically discriminate based on 'type' field
                if model_data.get("type") == "image":
                    model_config = ImageModelConfig(**model_data)
                elif model_data.get("type") == "image-edit":
                    model_config = ImageEditModelConfig(**model_data)
                elif model_data.get("type") == "embedding":
                    model_config = EmbeddingModelConfig(**model_data)
                elif model_data.get("type") == "audio":
                    model_config = AudioModelConfig(**model_data)
                else:
                    model_config = TextModelConfig(**model_data)
                self.MODEL_CONFIGS[model_config.id] = model_config

            except json.JSONDecodeError as error:
                print(f"Error on {model_config_path} config file")
                print(error)
            except FileNotFoundError:
                print(f"Config file not found: {model_config_path}")


config = _Config()
