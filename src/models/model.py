from torch import nn
from msclap import CLAP

CLAP2022 = "CLAP2022"

MODEL_NAMES = [
    "CLAP"
]

VALID_MODEL_NAMES = [

]

def get_model(model_name: str) -> nn.Module:
    if model_name not in VALID_MODEL_NAMES:
        raise ValueError(f"Model name {model_name} not available")
    elif model_name == CLAP2022:
        return ClapModel(CLAP2022)


class ClapModel(nn.Module):
    def __init__(self, version: str):
        self.clap = CLAP(version=CLAP2022)
