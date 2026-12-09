from torch import nn
from msclap import CLAP

MODEL_NAMES = [
    "CLAP"
]

def get_model(model_name: str) -> nn.Module:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Model name {model_name} not available")
    elif model_name == "CLAP":
        return ClapModel()


class ClapModel(nn.Module):
    def __init__(self):
        self.clap = CLAP(version='2022')
