from torch import nn
from msclap import CLAP

from src.config.config import load_yml_config
config = load_yml_config("src/config/models.yml")
print(len(config.models))

CLAP2022 = "CLAP2022"
VALID_MODEL_NAMES = [
    CLAP2022
]


MLP = "MLP"
BILSTM = "BILSTM"
VALID_HEAD_TYPES = [
    MLP,
    BILSTM
]

def get_model(model_name: str) -> nn.Module:
    if model_name not in VALID_MODEL_NAMES:
        raise ValueError(f"Model name {model_name} not available")
    # elif model_name == CLAP2022:
    #     return ClapModel(CLAP2022)

def build_head(head_type: str, input_classes: int, output_classes: int, layers: int, hidden: int):
    if head_type not in VALID_HEAD_TYPES:
        raise ValueError(f"Head type {head_type} not available")
    elif head_type == MLP:
        pass
    elif head_type == BILSTM:
        pass

class KWYNModel(nn.Module):
    def __init__(
            self, 
            foundation_model_name: str, 
            num_classes: int,
            classification_layers: int = 2,
            classification_hidden: int = 1024):
        
        self.foundation_model = get_model(foundation_model_name)
        # self.head = build_head(
        #                 input_classes=
        #                 output_classes=num_classes, 
        #                 layers=classification_layers
        #                 hidden=classification_hidden)


class ClapModel(nn.Module):
    def __init__(self, version: str):
        self.clap = CLAP(version=CLAP2022)
