import csv
import os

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
        self.ds = hf_dataset
        self.target_len = target_len

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict:
        item = self.ds[idx]
        waveform = item["audio"].get_all_samples().data.squeeze(0)
        waveform = _fix_length(waveform, self.target_len)
        return {"x": waveform, "label": int(item["label"])}


def make_dataset(
    dataset_path: str,
    fold: str,
    batch_size: int,
    num_workers: int,
    sampling_rate: int,
    duration: int = 5,
):
    if dataset_path not in VALID_DATASET_PATHS:
        raise ValueError(f"Dataset path {dataset_path} not available")

    dataset = get_raw_data(dataset_path=dataset_path, sampling_rate=sampling_rate)

    train_set, val_set, test_set = split_dataset(
        dataset, fold, target_len=duration * sampling_rate
    )

    train_loader = DataLoader(
        train_set, 
        batch_size=batch_size, 
        num_workers=num_workers, 
        shuffle=True
        )
    val_loader = DataLoader(
        val_set, 
        batch_size=batch_size, 
        num_workers=num_workers, 
        shuffle=False
        )
    test_loader = DataLoader(
        test_set, 
        batch_size=batch_size, 
        num_workers=num_workers, 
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


def split_dataset(dataset: HFDataset, fold: str, target_len: int = 5 * 44100):
    train_indices, val_indices, test_indices = [], [], []
    # Read only the "fold" column so we don't decode every audio file while splitting.
    for i, example_fold in enumerate(tqdm(dataset["fold"], desc="Building loaders")):
        if str(example_fold) != str(fold):
            train_indices.append(i)
        else:
            val_indices.append(i)

    if len(test_indices) == 0:
        test_indices = val_indices

    audio_dataset = AudioDataset(dataset, target_len=target_len)
    train_set = Subset(audio_dataset, indices=train_indices)
    val_set = Subset(audio_dataset, indices=val_indices)
    test_set = Subset(audio_dataset, indices=test_indices)

    return train_set, val_set, test_set