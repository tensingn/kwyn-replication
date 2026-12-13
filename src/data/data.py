import csv
import os
from typing import Optional, Union

import torch
from datasets import Audio, Dataset as HFDataset, load_dataset
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm

ESC50 = "ashraq/esc50"
ESC50_LOCAL = "src/data/local/ESC-50-master/meta/esc50.csv"

VALID_DATASET_PATHS = [
    ESC50,
    ESC50_LOCAL
]


def _fix_length(waveform: torch.Tensor, target_len: int) -> torch.Tensor:
    """Repeat-pad or truncate a 1D waveform tensor to `target_len` samples."""
    n = waveform.shape[0]
    if n < target_len:
        repeat_factor = (target_len + n - 1) // n
        waveform = waveform.repeat(repeat_factor)[:target_len]
    elif n > target_len:
        waveform = waveform[:target_len]
    return waveform


class AudioDataset(Dataset):
    """PyTorch Dataset wrapping a Hugging Face Dataset with decoded fixed-length audio."""

    def __init__(self, hf_dataset: HFDataset, target_len: int):
        self.target_len = target_len
        self.folds = [str(f) for f in hf_dataset["fold"]]
        self.labels = torch.tensor([int(label) for label in hf_dataset["label"]], dtype=torch.long)

        waveforms = []
        for item in tqdm(hf_dataset, desc="Caching audio"):
            waveform = item["audio"].get_all_samples().data.squeeze(0)
            waveforms.append(_fix_length(waveform, self.target_len))
        self.waveforms = torch.stack(waveforms)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {"x": self.waveforms[idx], "label": self.labels[idx]}


def build_audio_dataset(
    dataset_path: str,
    sampling_rate: int,
    duration: int = 5,
) -> AudioDataset:
    if dataset_path not in VALID_DATASET_PATHS:
        raise ValueError(f"Dataset path {dataset_path} not available")

    dataset = get_raw_data(dataset_path=dataset_path, sampling_rate=sampling_rate)
    return AudioDataset(dataset, target_len=duration * sampling_rate)


def make_dataset(
    dataset_path: str,
    fold: str,
    batch_size: int,
    num_workers: int,
    sampling_rate: int,
    duration: int = 5,
    audio_dataset: Optional[AudioDataset] = None,
):
    if audio_dataset is None:
        audio_dataset = build_audio_dataset(
            dataset_path=dataset_path,
            sampling_rate=sampling_rate,
            duration=duration,
        )

    train_set, val_set, test_set = split_dataset(audio_dataset, fold)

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


def get_raw_data(dataset_path: str, sampling_rate: int) -> HFDataset:
    if os.path.exists(dataset_path):
        audio_dir = os.path.join(os.path.dirname(os.path.dirname(dataset_path)), "audio")
        paths, folds, labels = [], [], []
        with open(dataset_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            _ = next(reader)
            for row in reader:
                paths.append(os.path.join(audio_dir, row[0]))
                folds.append(str(row[1]))
                labels.append(int(row[2]))

        dataset = HFDataset.from_dict({"audio": paths, "fold": folds, "label": labels})
    else:
        dataset = load_dataset(path=dataset_path, split="train")
        if "label" not in dataset.column_names and "target" in dataset.column_names:
            dataset = dataset.rename_column("target", "label")

    return dataset.cast_column("audio", Audio(sampling_rate=sampling_rate, num_channels=1))


def split_dataset(
    dataset: Union[AudioDataset, HFDataset],
    fold: str,
    target_len: int = 5 * 44100,
):
    if isinstance(dataset, AudioDataset):
        audio_dataset = dataset
        folds = audio_dataset.folds
    else:
        folds = [str(f) for f in dataset["fold"]]
        audio_dataset = AudioDataset(dataset, target_len=target_len)

    train_indices, val_indices, test_indices = [], [], []
    for i, example_fold in enumerate(tqdm(folds, desc="Building loaders")):
        if str(example_fold) != str(fold):
            train_indices.append(i)
        else:
            val_indices.append(i)

    if len(test_indices) == 0:
        test_indices = val_indices

    train_set = Subset(audio_dataset, indices=train_indices)
    val_set = Subset(audio_dataset, indices=val_indices)
    test_set = Subset(audio_dataset, indices=test_indices)

    return train_set, val_set, test_set