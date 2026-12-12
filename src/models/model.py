import json

from torch import nn
from msclap import CLAP

from src.models.masked import MaskModule

CLAP2022 = "clap"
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
    elif model_name == CLAP2022:
        return ClapModel()

def build_head(head_type: str, input_classes: int, output_classes: int, num_layers: int, hidden: int):
    if head_type not in VALID_HEAD_TYPES:
        raise ValueError(f"Head type {head_type} not available")
    elif head_type == MLP:
        return MLPHead(input_classes=input_classes, output_classes=output_classes, num_layers=num_layers, hidden=hidden)
    elif head_type == BILSTM:
        pass

class KWYNModel(nn.Module):
    def __init__(
            self, 
            foundation_model_name: str,
            head_type: str,
            input_classes: int,
            output_classes: int,
            classification_layers: int = 2,
            classification_hidden: int = 1024):
        super().__init__()
        self.foundation_model = get_model(foundation_model_name)
        self.head = build_head(
                        head_type=head_type,
                        input_classes=input_classes,
                        output_classes=output_classes, 
                        num_layers=classification_layers,
                        hidden=classification_hidden)

    def forward(self, x):
        return self.head(self.foundation_model(x))


class ClapModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.clap = CLAP(version='2022')
        self.clap_module = self.clap.clap

    def forward(self, x):
        return self.clap.get_audio_embeddings(x)

class MLPHead(nn.Module):
    def __init__(self, input_classes: int, output_classes: int, num_layers: int, hidden: int):
        super().__init__()
        
        layers: list[nn.Module] = [
            nn.Linear(input_classes, hidden if num_layers > 1 else output_classes)
        ]
        for i in range(1, num_layers):
            layers.append(nn.ReLU())
            layers.append(nn.Linear(hidden, output_classes if i == num_layers - 1 else hidden))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    def make_clap_masks(model: nn.Module,
                    mask_module: nn.Module = MaskModule
                    ) -> nn.Module:
        for n, m in model.named_modules():
            if n in layers.keys():
                num_features = layers[n]['num_features']
                feature_dim = layers[n].get('feature_dim', 1)
                m.mask_module = mask_module(num_features, feature_dim)
                def hook(model, input, output):
                    return model.mask_module(output)
                m.register_forward_hook(hook)
        return model
