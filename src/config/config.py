from dataclasses import dataclass

import yaml

def load_yml_config(path: str):
    with open(path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    
    models = []
    for c in data["models"]:
        m = ModelConfig(name=c["name"], embedding_dim=c["embedding_dim"])
        models.append(m)

    config = Config(models=models)

    return config

@dataclass
class ModelConfig:
    name: str
    embedding_dim: str

@dataclass
class Config:
    models: list[ModelConfig]

