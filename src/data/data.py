import csv
import os
import random
from collections import Counter
from typing import Optional, Union

import torch
from datasets import Audio, Dataset as HFDataset, DatasetDict, concatenate_datasets, load_dataset
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchaudio.datasets import SPEECHCOMMANDS
from tqdm.auto import tqdm

from src.config.config import KWS, TASKS, TaskConfig

ESC50 = "ashraq/esc50"
ESC50_LOCAL = "src/data/local/ESC-50-master/meta/esc50.csv"
SPEECH_COMMANDS = "google/speech_commands"

VALID_DATASET_PATHS = [
    ESC50,
    ESC50_LOCAL,
    SPEECH_COMMANDS
]

KWS_NEGATIVE_LABEL = 0
KWS_POSITIVE_LABEL = 1
KWS_BACKGROUND_LABEL = 2
KWS_LABEL_NAMES = {
    KWS_NEGATIVE_LABEL: "negative",
    KWS_POSITIVE_LABEL: "positive",
    KWS_BACKGROUND_LABEL: "background",
}
KWS_BG_FOLDER = "_background_noise_"
KWS_BG_CHUNK_DURATION = 1.0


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
    """PyTorch Dataset wrapping a Hugging Face Dataset with fixed-length audio.

    For KWS, background examples are virtual entries sampled dynamically (random 1s
    offset and random gain) from disjoint per-fold regions of the Speech Commands
    ``_background_noise_`` recordings during training, and deterministically during
    validation/testing.
    """

    def __init__(
        self,
        hf_dataset: HFDataset,
        target_len: int,
        cache_audio: Optional[bool] = None,
        task: Optional[str] = None,
        target_word: Optional[str] = None,
        label_names: Optional[dict[int, str]] = None,
        bg_waveforms: Optional[dict[str, list[torch.Tensor]]] = None,
        bg_folds: Optional[list[str]] = None,
        bg_chunk_len: Optional[int] = None,
        background_gain_min: float = 0.0,
        background_gain_max: float = 1.0,
        bg_seed: int = 42,
        deterministic_folds: Optional[set[str]] = None,
    ):
        self.hf_dataset = hf_dataset
        self.num_speech = len(hf_dataset)
        self.target_len = target_len
        self.task = task
        self.target_word = target_word
        self.label_names = label_names

        self.bg_waveforms = bg_waveforms
        self.bg_folds = bg_folds or []
        self.bg_chunk_len = bg_chunk_len if bg_chunk_len is not None else target_len
        self.background_gain_min = background_gain_min
        self.background_gain_max = background_gain_max
        self.bg_seed = bg_seed
        self.deterministic_folds = (
            set(deterministic_folds) if deterministic_folds is not None else {"validation", "test"}
        )

        if self.bg_folds:
            if not self.bg_waveforms:
                raise ValueError("bg_waveforms must be provided when bg_folds is non-empty")
            for fold in set(self.bg_folds):
                if not self.bg_waveforms.get(fold):
                    raise ValueError(f"No background waveforms available for fold {fold!r}")

        speech_folds = [str(f) for f in hf_dataset["fold"]]
        speech_labels = [int(label) for label in hf_dataset["label"]]
        self.folds = speech_folds + list(self.bg_folds)
        self.labels = torch.tensor(
            speech_labels + [KWS_BACKGROUND_LABEL] * len(self.bg_folds),
            dtype=torch.long,
        )

        # Cache decoded speech waveforms in RAM only for small datasets; decode lazily for large ones (e.g., Speech Commands).
        # Background parent waveforms (~25 MB total) are always kept in RAM and sliced on the fly.
        self.cache_audio = (len(hf_dataset) <= 10_000) if cache_audio is None else cache_audio
        self.waveforms: Optional[torch.Tensor] = None
        if self.cache_audio:
            self.waveforms = torch.empty((len(hf_dataset), target_len), dtype=torch.float32)
            for i, item in enumerate(tqdm(hf_dataset, desc="Caching audio")):
                self.waveforms[i] = self._decode_waveform(item["audio"])

    def _decode_waveform(self, audio_obj) -> torch.Tensor:
        waveform = audio_obj.get_all_samples().data.squeeze(0)
        return _fix_length(waveform, self.target_len)

    def _sample_background(self, bg_idx: int) -> torch.Tensor:
        fold = self.bg_folds[bg_idx]
        candidates = self.bg_waveforms[fold]
        if fold in self.deterministic_folds:
            rng = random.Random(self.bg_seed + bg_idx)
            wf = candidates[rng.randrange(len(candidates))]
            max_start = wf.shape[0] - self.bg_chunk_len
            start = rng.randint(0, max_start) if max_start > 0 else 0
            gain = rng.uniform(self.background_gain_min, self.background_gain_max)
        else:
            wf = candidates[torch.randint(len(candidates), (1,)).item()]
            max_start = wf.shape[0] - self.bg_chunk_len
            start = torch.randint(max_start + 1, (1,)).item() if max_start > 0 else 0
            gain = self.background_gain_min + (
                (self.background_gain_max - self.background_gain_min) * torch.rand(1).item()
            )
        chunk = wf[start : start + self.bg_chunk_len] * gain
        return _fix_length(chunk, self.target_len)

    def get_class_distribution(self, indices: Optional[list[int]] = None) -> dict:
        """Return class counts, percentages, and task metadata (JSON-serializable for logging)."""
        labels = self.labels if indices is None else self.labels[indices]
        total = int(labels.numel())
        counts: dict[str, int] = {}
        if self.label_names is not None:
            for label_id, name in self.label_names.items():
                counts[name] = int((labels == label_id).sum().item())
        else:
            for label_id in torch.unique(labels, sorted=True).tolist():
                counts[str(label_id)] = int((labels == label_id).sum().item())

        return {
            "task": self.task,
            "target_word": self.target_word,
            "total": total,
            "counts": counts,
            "percentages": {
                name: (100.0 * count / total if total > 0 else 0.0)
                for name, count in counts.items()
            },
        }

    def print_class_distribution(
        self,
        indices: Optional[list[int]] = None,
        split_name: Optional[str] = None,
    ) -> dict:
        """Print and return class distribution (and target word when task is KWS)."""
        dist = self.get_class_distribution(indices=indices)
        split_label = split_name if split_name is not None else "all splits"
        if self.task == KWS:
            header = f'KWS target word: "{self.target_word}" ({split_label}, n={dist["total"]})'
        else:
            header = f"Class distribution ({split_label}, n={dist['total']})"
        print(header)
        for name, count in dist["counts"].items():
            pct = dist["percentages"][name]
            print(f"  {name:<12} {count:>7} ({pct:5.2f}%)")
        return dist

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        if idx >= self.num_speech:
            waveform = self._sample_background(idx - self.num_speech)
        elif self.waveforms is not None:
            waveform = self.waveforms[idx]
        else:
            waveform = self._decode_waveform(self.hf_dataset[idx]["audio"])
        return {"x": waveform, "label": self.labels[idx]}


def _validate_task_args(
    dataset_path: str,
    task: Optional[str],
    target_word: Optional[str],
    task_config: Optional[TaskConfig],
) -> None:
    if task is None:
        return
    if task not in TASKS:
        raise ValueError(f"Task {task!r} not available. Valid tasks: {TASKS}")
    if task == KWS:
        if dataset_path != SPEECH_COMMANDS:
            raise ValueError(f"Task {KWS!r} is only supported for {SPEECH_COMMANDS!r}, got {dataset_path!r}")
        if not target_word:
            raise ValueError(f"target_word must be provided when task is {KWS!r}")
        if task_config is None:
            raise ValueError(f"task_config must be provided when task is {KWS!r}")
        if not (0.0 <= task_config.background_gain_min <= task_config.background_gain_max):
            raise ValueError(
                f"Invalid background gain range: "
                f"[{task_config.background_gain_min}, {task_config.background_gain_max}]"
            )
        if (
            task_config.negative_to_positive_ratio is not None
            and task_config.negative_to_positive_ratio <= 0
        ):
            raise ValueError(
                f"negative_to_positive_ratio must be > 0, "
                f"got {task_config.negative_to_positive_ratio}"
            )
        if task_config.num_classes_override is not None and task_config.num_classes_override != len(KWS_LABEL_NAMES):
            raise ValueError(
                f"Task {KWS!r} produces {len(KWS_LABEL_NAMES)} classes, "
                f"but task_config.num_classes_override is {task_config.num_classes_override}"
            )


def build_audio_dataset(
    dataset_path: str,
    sampling_rate: int,
    duration: int = 5,
    cache_audio: Optional[bool] = None,
    task: Optional[str] = None,
    target_word: Optional[str] = None,
    task_config: Optional[TaskConfig] = None,
) -> AudioDataset:
    if dataset_path not in VALID_DATASET_PATHS:
        raise ValueError(f"Dataset path {dataset_path} not available")
    _validate_task_args(dataset_path, task, target_word, task_config)

    if task == KWS:
        dataset, sc_path = _load_speech_commands(
            task=task,
            target_word=target_word,
            negative_to_positive_ratio=task_config.negative_to_positive_ratio,
            return_path=True,
        )
        dataset = dataset.cast_column("audio", Audio(sampling_rate=sampling_rate, num_channels=1))
        bg_chunk_len = int(round(KWS_BG_CHUNK_DURATION * sampling_rate))
        bg_waveforms = _load_background_noise_waveforms(
            sc_path=sc_path,
            sampling_rate=sampling_rate,
            chunk_len=bg_chunk_len,
        )
        pos_counts_by_fold = Counter(
            str(fold)
            for fold, label in zip(dataset["fold"], dataset["label"])
            if int(label) == KWS_POSITIVE_LABEL
        )
        bg_folds: list[str] = []
        for fold_name in ["train", "validation", "test"]:
            bg_folds.extend([fold_name] * pos_counts_by_fold.get(fold_name, 0))

        audio_dataset = AudioDataset(
            dataset,
            target_len=duration * sampling_rate,
            cache_audio=cache_audio,
            task=task,
            target_word=target_word,
            label_names=KWS_LABEL_NAMES,
            bg_waveforms=bg_waveforms,
            bg_folds=bg_folds,
            bg_chunk_len=bg_chunk_len,
            background_gain_min=task_config.background_gain_min,
            background_gain_max=task_config.background_gain_max,
        )
        audio_dataset.print_class_distribution(split_name="all splits")
        return audio_dataset

    dataset = get_raw_data(dataset_path=dataset_path, sampling_rate=sampling_rate)
    return AudioDataset(
        dataset,
        target_len=duration * sampling_rate,
        cache_audio=cache_audio,
        task=task,
        target_word=target_word,
    )


def _make_weighted_sampler(subset: Subset, num_samples: Optional[int] = None) -> WeightedRandomSampler:
    """Create a class-balanced WeightedRandomSampler for a Subset of an AudioDataset.

    Defaults ``num_samples`` to ``num_present_classes * min_class_count`` (i.e. ``3 * min`` for
    3-class KWS) so each epoch draws ~1x the minority class per class instead of heavily
    oversampling inside a single epoch.
    """
    labels = subset.dataset.labels[subset.indices]
    class_counts = torch.bincount(labels)
    class_weights = torch.zeros(len(class_counts), dtype=torch.double)
    present = class_counts > 0
    class_weights[present] = 1.0 / class_counts[present].double()
    sample_weights = class_weights[labels]
    if num_samples is None:
        num_present = int(present.sum().item())
        min_count = int(class_counts[present].min().item())
        num_samples = num_present * min_count
    print(f"WeightedRandomSampler: {num_samples} samples/epoch (dataset size: {len(subset)})")
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=num_samples,
        replacement=True,
    )


def make_dataloaders(
    dataset_path: str,
    val_fold: str,
    batch_size: int,
    num_workers: int,
    sampling_rate: int,
    test_fold: Optional[str] = None,
    duration: int = 5,
    audio_dataset: Optional[AudioDataset] = None,
    task: Optional[str] = None,
    target_word: Optional[str] = None,
    task_config: Optional[TaskConfig] = None,
):
    if audio_dataset is None:
        audio_dataset = build_audio_dataset(
            dataset_path=dataset_path,
            sampling_rate=sampling_rate,
            duration=duration,
            task=task,
            target_word=target_word,
            task_config=task_config,
        )

    train_set, val_set, test_set = split_dataset(dataset=audio_dataset, val_fold=val_fold, test_fold=test_fold, target_len=duration * sampling_rate)

    pin_memory = torch.cuda.is_available()
    train_sampler = (
        _make_weighted_sampler(train_set)
        if getattr(train_set.dataset, "task", None) == KWS
        else None
    )
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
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


def _load_background_noise_waveforms(
    sc_path: str,
    sampling_rate: int,
    chunk_len: int,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> dict[str, list[torch.Tensor]]:
    """Load Speech Commands background noise files and split each into disjoint fold regions."""
    if chunk_len <= 0:
        raise ValueError(f"chunk_len must be > 0, got {chunk_len}")
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1.0:
        raise ValueError(f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}")

    bg_dir = os.path.join(sc_path, KWS_BG_FOLDER)
    if not os.path.isdir(bg_dir):
        raise FileNotFoundError(f"Background noise directory not found: {bg_dir}")

    bg_paths = sorted(
        os.path.join(bg_dir, name)
        for name in os.listdir(bg_dir)
        if name.lower().endswith(".wav")
    )
    if not bg_paths:
        raise FileNotFoundError(f"No .wav files found in background noise directory: {bg_dir}")

    bg_ds = HFDataset.from_dict({"audio": bg_paths}).cast_column(
        "audio", Audio(sampling_rate=sampling_rate, num_channels=1)
    )

    fold_waveforms: dict[str, list[torch.Tensor]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    for item in bg_ds:
        wf = item["audio"].get_all_samples().data.squeeze(0).to(torch.float32)
        n = wf.shape[0]
        if n < chunk_len:
            continue

        if n >= 3 * chunk_len:
            n_val = max(chunk_len, int(round(n * val_ratio))) if val_ratio > 0 else 0
            n_test = max(chunk_len, int(round(n * test_ratio))) if test_ratio > 0 else 0
            if n - n_val - n_test < chunk_len:
                excess = chunk_len - (n - n_val - n_test)
                if n_test >= n_val:
                    trim = min(excess, max(0, n_test - chunk_len))
                    n_test -= trim
                    n_val -= excess - trim
                else:
                    trim = min(excess, max(0, n_val - chunk_len))
                    n_val -= trim
                    n_test -= excess - trim
        else:
            n_val = 0
            n_test = 0

        n_train = n - n_val - n_test
        fold_waveforms["train"].append(wf[:n_train])
        if n_val >= chunk_len:
            fold_waveforms["validation"].append(wf[n_train : n_train + n_val])
        if n_test >= chunk_len:
            fold_waveforms["test"].append(wf[n_train + n_val :])

    return fold_waveforms


def _load_speech_commands(
    root: str = "src/data/local",
    url: str = "speech_commands_v0.01",
    task: Optional[str] = None,
    target_word: Optional[str] = None,
    negative_to_positive_ratio: Optional[float] = None,
    seed: int = 42,
    return_path: bool = False,
) -> Union[HFDataset, tuple[HFDataset, str]]:
    """Load Speech Commands v0.01 splits via torchaudio into an HFDataset with fold labels."""
    os.makedirs(root, exist_ok=True)
    records = []
    sc_path = None
    for subset, fold_name in [("training", "train"), ("validation", "validation"), ("testing", "test")]:
        sc = SPEECHCOMMANDS(root=root, url=url, download=True, subset=subset)
        if sc_path is None:
            sc_path = sc._path
        for i in range(len(sc)):
            relpath, _, label_str, _, _ = sc.get_metadata(i)
            records.append((os.path.join(sc._archive, relpath), fold_name, label_str))

    if task == KWS:
        if not target_word:
            raise ValueError(f"target_word must be provided when task is {KWS!r}")

        available_labels = sorted({r[2] for r in records})
        if target_word not in available_labels:
            raise ValueError(
                f"target_word {target_word!r} not found in Speech Commands classes: {available_labels}"
            )

        if negative_to_positive_ratio is not None:
            if negative_to_positive_ratio <= 0:
                raise ValueError(
                    f"negative_to_positive_ratio must be > 0, got {negative_to_positive_ratio}"
                )
            rng = random.Random(seed)
            sampled_records = []
            for fold_name in ["train", "validation", "test"]:
                pos_recs = [r for r in records if r[1] == fold_name and r[2] == target_word]
                neg_recs = [r for r in records if r[1] == fold_name and r[2] != target_word]
                max_neg = int(round(len(pos_recs) * negative_to_positive_ratio))
                if len(neg_recs) > max_neg:
                    neg_recs = rng.sample(neg_recs, max_neg)
                sampled_records.extend(pos_recs)
                sampled_records.extend(neg_recs)
            records = sampled_records

        dataset = HFDataset.from_dict({
            "audio": [r[0] for r in records],
            "fold": [r[1] for r in records],
            "label": [
                KWS_POSITIVE_LABEL if r[2] == target_word else KWS_NEGATIVE_LABEL
                for r in records
            ],
        })
    else:
        label_to_id = {name: idx for idx, name in enumerate(sorted({r[2] for r in records}))}
        dataset = HFDataset.from_dict({
            "audio": [r[0] for r in records],
            "fold": [r[1] for r in records],
            "label": [label_to_id[r[2]] for r in records],
        })

    if return_path:
        return dataset, sc_path
    return dataset


def get_raw_data(
    dataset_path: str,
    sampling_rate: int,
    task: Optional[str] = None,
    target_word: Optional[str] = None,
    task_config: Optional[TaskConfig] = None,
) -> HFDataset:
    _validate_task_args(dataset_path, task, target_word, task_config)
    if dataset_path == SPEECH_COMMANDS:
        dataset = _load_speech_commands(
            task=task,
            target_word=target_word,
        )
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

    if audio_dataset.task == KWS:
        audio_dataset.deterministic_folds = (
            {val_fold_str, test_fold_str} if test_fold_str is not None else {val_fold_str}
        )
        audio_dataset.print_class_distribution(indices=train_indices, split_name="train")
        audio_dataset.print_class_distribution(indices=val_indices, split_name=val_fold_str)
        if test_indices is not val_indices:
            audio_dataset.print_class_distribution(indices=test_indices, split_name=test_fold_str)

    train_set = Subset(audio_dataset, indices=train_indices)
    val_set = Subset(audio_dataset, indices=val_indices)
    test_set = Subset(audio_dataset, indices=test_indices)

    return train_set, val_set, test_set