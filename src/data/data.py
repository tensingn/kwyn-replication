import csv
import os
from typing import Optional, Union

import torch
from datasets import Audio, Dataset as HFDataset, DatasetDict, concatenate_datasets, load_dataset
from torch.utils.data import DataLoader, Dataset, Subset
from torchaudio.datasets import SPEECHCOMMANDS
from tqdm.auto import tqdm

ESC50 = "ashraq/esc50"
ESC50_LOCAL = "src/data/local/ESC-50-master/meta/esc50.csv"
SPEECH_COMMANDS = "google/speech_commands"

VALID_DATASET_PATHS = [
    ESC50,
    ESC50_LOCAL,
    SPEECH_COMMANDS
]


def _fix_length(waveform: torch.Tensor, target_len: int) -> torch.Tensor:
    """Repeat-pad or truncate a 1D waveform tensor to `target_len` samples."""
    n = waveform.shape[0]
    if n == 0:
        return torch.zeros(target_len, dtype=waveform.dtype)
    if n < target_len:
        repeat_factor = (target_len + n - 1) // n
        waveform = waveform.repeat(repeat_factor)[:target_len]
    elif n > target_len:
        waveform = waveform[:target_len]
    return waveform


class AudioDataset(Dataset):
    """PyTorch Dataset wrapping a Hugging Face Dataset with fixed-length audio."""

    def __init__(
        self,
        hf_dataset: HFDataset,
        target_len: int,
        cache_audio: Optional[bool] = None,
    ):
        self.hf_dataset = hf_dataset
        self.target_len = target_len
        self.folds = [str(f) for f in hf_dataset["fold"]]
        self.labels = torch.tensor([int(label) for label in hf_dataset["label"]], dtype=torch.long)

        # Cache decoded waveforms in RAM only for small datasets; decode lazily for large ones (e.g., Speech Commands).
        self.cache_audio = (len(hf_dataset) <= 10_000) if cache_audio is None else cache_audio
        self.waveforms: Optional[torch.Tensor] = None
        if self.cache_audio:
            self.waveforms = torch.empty((len(hf_dataset), target_len), dtype=torch.float32)
            for i, item in enumerate(tqdm(hf_dataset, desc="Caching audio")):
                self.waveforms[i] = self._decode_waveform(item["audio"])

    def _decode_waveform(self, audio_obj) -> torch.Tensor:
        waveform = audio_obj.get_all_samples().data.squeeze(0)
        return _fix_length(waveform, self.target_len)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        waveform = (
            self.waveforms[idx]
            if self.waveforms is not None
            else self._decode_waveform(self.hf_dataset[idx]["audio"])
        )
        return {"x": waveform, "label": self.labels[idx]}


def build_audio_dataset(
    dataset_path: str,
    sampling_rate: int,
    duration: int = 5,
    cache_audio: Optional[bool] = None,
) -> AudioDataset:
    if dataset_path not in VALID_DATASET_PATHS:
        raise ValueError(f"Dataset path {dataset_path} not available")

    dataset = get_raw_data(dataset_path=dataset_path, sampling_rate=sampling_rate)
    return AudioDataset(dataset, target_len=duration * sampling_rate, cache_audio=cache_audio)


def make_dataloaders(
    dataset_path: str,
    val_fold: str,
    batch_size: int,
    num_workers: int,
    sampling_rate: int,
    test_fold: Optional[str] = None,
    duration: int = 5,
    audio_dataset: Optional[AudioDataset] = None,
):
    if audio_dataset is None:
        audio_dataset = build_audio_dataset(
            dataset_path=dataset_path,
            sampling_rate=sampling_rate,
            duration=duration,
        )

    train_set, val_set, test_set = split_dataset(dataset=audio_dataset, val_fold=val_fold, test_fold=test_fold, target_len=duration * sampling_rate)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set, 
        batch_size=batch_size, 
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True
        )
    val_loader = DataLoader(
        val_set, 
        batch_size=batch_size, 
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False
        )
    test_loader = DataLoader(
        test_set, 
        batch_size=batch_size, 
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False
        )

    return train_loader, val_loader, test_loader


def _load_speech_commands(
    root: str = "src/data/local",
    url: str = "speech_commands_v0.01",
) -> HFDataset:
    """Load Speech Commands splits via torchaudio into an HFDataset with fold labels."""
    os.makedirs(root, exist_ok=True)
    records = []
    for subset, fold_name in [("training", "train"), ("validation", "validation"), ("testing", "test")]:
        sc = SPEECHCOMMANDS(root=root, url=url, download=True, subset=subset)
        for i in range(len(sc)):
            relpath, _, label_str, _, _ = sc.get_metadata(i)
            records.append((os.path.join(sc._archive, relpath), fold_name, label_str))

    label_to_id = {name: idx for idx, name in enumerate(sorted({r[2] for r in records}))}
    return HFDataset.from_dict({
        "audio": [r[0] for r in records],
        "fold": [r[1] for r in records],
        "label": [label_to_id[r[2]] for r in records],
    })


def get_raw_data(dataset_path: str, sampling_rate: int) -> HFDataset:
    if dataset_path == SPEECH_COMMANDS:
        dataset = _load_speech_commands()
    elif os.path.exists(dataset_path):
        audio_dir = os.path.join(os.path.dirname(os.path.dirname(dataset_path)), "audio")
        paths, folds, labels = [], [], []
        with open(dataset_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            _ = next(reader)
            for row in reader:
                paths.append(row[0] if os.path.exists(row[0]) else os.path.join(audio_dir, row[0]))
                folds.append(str(row[1]))
                labels.append(int(row[2]))

        dataset = HFDataset.from_dict({"audio": paths, "fold": folds, "label": labels})
    else:
        loaded = load_dataset(path=dataset_path)
        if isinstance(loaded, DatasetDict):
            splits = []
            for split_name, split_ds in loaded.items():
                if "fold" not in split_ds.column_names:
                    split_ds = split_ds.add_column("fold", [split_name] * len(split_ds))
                splits.append(split_ds)
            dataset = splits[0] if len(splits) == 1 else concatenate_datasets(splits)
        else:
            dataset = loaded
            if "fold" not in dataset.column_names:
                dataset = dataset.add_column("fold", ["train"] * len(dataset))

        if "label" not in dataset.column_names and "target" in dataset.column_names:
            dataset = dataset.rename_column("target", "label")

    return dataset.cast_column("audio", Audio(sampling_rate=sampling_rate, num_channels=1))


def split_dataset(
    dataset: Union[AudioDataset, HFDataset],
    val_fold: str,
    target_len: int,
    test_fold: Optional[str] = None
):
    print(f"target len: {target_len}")
    if isinstance(dataset, AudioDataset):
        audio_dataset = dataset
        folds = audio_dataset.folds
    else:
        folds = [str(f) for f in dataset["fold"]]
        audio_dataset = AudioDataset(dataset, target_len=target_len)

    train_indices, val_indices, test_indices = [], [], []
    val_fold_str = str(val_fold)
    test_fold_str = str(test_fold) if test_fold is not None else None
    for i, example_fold in enumerate(tqdm(folds, desc="Building loaders")):
        fold_str = str(example_fold)
        if fold_str == val_fold_str:
            val_indices.append(i)
        elif test_fold_str is not None and fold_str == test_fold_str:
            test_indices.append(i)
        else:
            train_indices.append(i)

    if not val_indices:
        raise ValueError(f"val_fold {val_fold!r} matched 0 examples")
    if test_fold is None or test_fold_str == val_fold_str:
        test_indices = val_indices
    elif not test_indices:
        raise ValueError(f"test_fold {test_fold!r} matched 0 examples")
    if not train_indices:
        raise ValueError("No training examples remaining after removing val/test folds")

    train_set = Subset(audio_dataset, indices=train_indices)
    val_set = Subset(audio_dataset, indices=val_indices)
    test_set = Subset(audio_dataset, indices=test_indices)

    return train_set, val_set, test_set