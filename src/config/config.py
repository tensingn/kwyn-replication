from dataclasses import dataclass

import yaml

def load_yml_config(models_path: str, datasets_path: str):
    with open(models_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    
    models = []
    for c in data["models"]:
        layers_to_mask = []
        for l in c["layers_to_mask"]:
            layers_to_mask.append(LayerConfig(name=l["name"], num_features=l["num_features"]))

        m = ModelConfig(
                name=c["name"], 
                embedding_dim=c["embedding_dim"], 
                head_type=c["head_type"],
                layers_to_mask=layers_to_mask,
                layer_stop_idx=c["layer_stop_idx"])
        models.append(m)

    with open(datasets_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    datasets = []
    for c in data["datasets"]:
        d = DatasetConfig(
                name=c["name"],
                num_classes=c["num_classes"],
                sampling_rate=c["sampling_rate"],
                duration=c["duration"])
        datasets.append(d)

    config = Config(models=models, datasets=datasets)

    return config

@dataclass
class LayerConfig:
    name: str
    num_features: int
    feature_dim: int = 1

@dataclass
class ModelConfig:
    name: str
    embedding_dim: str
    head_type: str
    layers_to_mask: list[LayerConfig]
    layer_stop_idx: int = -1

@dataclass
class DatasetConfig:
    name: str
    num_classes: int
    sampling_rate: int
    duration: int

@dataclass
class Config:
    models: list[ModelConfig]
    datasets: list[DatasetConfig]
