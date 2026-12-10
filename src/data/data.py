import os, json

import numpy as np
from datasets import load_dataset
from torch.utils.data import Subset, Dataset, DataLoader
from tqdm import trange

ESC50 = "ashraq/esc50"
ESC50_LOCAL = "src/data/local/ESC-50-master"

VALID_DATASET_PATHS = [
    ESC50
]

def make_dataset(dataset_path: str, fold: int, batch_size: int, num_workers: int):
    if dataset_path not in VALID_DATASET_PATHS:
        raise ValueError(f"Dataset path {dataset_path} not available")

    dataset = get_raw_data(dataset_path)

    train_set, val_set, test_set = split_dataset(dataset, fold)

    train_loader = DataLoader(
        train_set, 
        batch_size=batch_size, 
        collate_fn=collate_fn, 
        num_workers=num_workers, 
        shuffle=True
        )
    val_loader = DataLoader(
        val_set, 
        batch_size=batch_size, 
        collate_fn=collate_fn, 
        num_workers=num_workers, 
        shuffle=False
        )
    test_loader = DataLoader(
        test_set, 
        batch_size=batch_size, 
        collate_fn=collate_fn, 
        num_workers=num_workers, 
        shuffle=False
        )


def get_raw_data(dataset_path: str):
    if os.path.exists(dataset_path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            raw_data = [json.loads(line) for line in f]
    else:
        raw_data = load_dataset(path=dataset_path, split="train")

def split_dataset(dataset: Dataset, fold: int):
    train_indexes, val_indexes, test_indexes = [], [], []
    num_classes = 0
    for i in trange(len(dataset), desc='Building loaders'):
        example_fold = dataset[i]['metadata']['metadata']['fold'][fold]
        label = dataset[i]['metadata']['metadata']['label']
        if isinstance(label, list):
            if np.all([l in [0, 1] for l in label]):
                label = len(label)
            else:
                label = max(label)+1
        else:
            label = label+1
        if label>num_classes:
            num_classes = label
        if example_fold=='train':
            train_indexes.append(i)
        elif example_fold=='val':
            val_indexes.append(i)
        else:
            test_indexes.append(i)
    if len(test_indexes)==0:
        test_indexes=val_indexes

    train_set = Subset(dataset, indices=train_indexes)
    val_set = Subset(dataset, indices=val_indexes)
    test_set = Subset(dataset, indices=test_indexes)

    return train_set, val_set, test_set