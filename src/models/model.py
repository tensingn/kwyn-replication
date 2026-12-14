import json

import torchaudio
from torch import nn
from msclap import CLAP

from src.config.config import ModelConfig
from src.ops.device import use_cuda

CLAP2022 = "clap"
WAV2VEC = "wav2vec"
VALID_MODEL_NAMES = [
    CLAP2022,
    WAV2VEC
]


MLP = "MLP"
BILSTM = "BILSTM"
VALID_HEAD_TYPES = [
    MLP,
    BILSTM
]

def get_model(model_config: ModelConfig) -> nn.Module:
    model_name = model_config.name
    if model_name not in VALID_MODEL_NAMES:
        raise ValueError(f"Model name {model_name} not available")
    elif model_name == CLAP2022:
        return ClapModel()
    elif model_name == WAV2VEC:
        return Wav2VecModel(layer_idx=model_config.layer_stop_idx)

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
            foundation_model_config: ModelConfig,
            head_type: str,
            input_classes: int,
            output_classes: int,
            classification_layers: int = 2,
            classification_hidden: int = 1024):
        super().__init__()
        self.foundation_model = get_model(foundation_model_config)
        self.foundation_model_name = foundation_model_config.name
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
        self.clap = CLAP(version='2022', use_cuda=use_cuda)
        self.clap_module = self.clap.clap
        if hasattr(self.clap_module, "caption_encoder"):
            del self.clap_module.caption_encoder

    def forward(self, x):
        # preprocessed_audio = self.clap.preprocess_audio(x, resample=True).to(device)
        # return self.clap._get_audio_embeddings(preprocessed_audio)
        return self.clap_module.audio_encoder(x)[0]

class Wav2VecModel(nn.Module):
    def __init__(self,
                 layer_idx: int,
                 time_avg: bool=True
    ):
        super().__init__()
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.model_sr = bundle.sample_rate 
        wav2vec = bundle.get_model()
        if layer_idx!=-1:
            wav2vec.encoder.transformer.layers = wav2vec.encoder.transformer.layers[:layer_idx+1]
        self.wav2vec = wav2vec
        self.layer_idx = layer_idx
        self.time_avg = time_avg

    def forward(self, x):
        emb = self.wav2vec.extract_features(x)[0][self.layer_idx]
        if self.time_avg:
            emb = emb.mean(1) # B T C -> B C
        return emb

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
