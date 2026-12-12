import os, csv

import numpy as np
from datasets import load_dataset
from torch.utils.data import Subset, Dataset, DataLoader
from tqdm import trange

ESC50 = "ashraq/esc50"
ESC50_LOCAL = "src/data/local/ESC-50-master/meta/esc50.csv"

VALID_DATASET_PATHS = [
    ESC50,
    ESC50_LOCAL
]

def make_dataset(dataset_path: str, fold: str, batch_size: int, num_workers: int):
    if dataset_path not in VALID_DATASET_PATHS:
        raise ValueError(f"Dataset path {dataset_path} not available")

    dataset = get_raw_data(dataset_path)

    train_set, val_set, test_set = split_dataset(dataset, fold)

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


def get_raw_data(dataset_path: str):
    data = []
    if os.path.exists(dataset_path):
        with open(dataset_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            _ = next(reader)
            for row in reader:
                data.append({
                    "x": row[0],
                    "fold": row[1],
                    "y": int(row[2])
                })
    else:
        raise Exception('not found')
        #raw_data = load_dataset(path=dataset_path, split="train")
    
    return data

def split_dataset(dataset: Dataset, fold: str):
    train_indices, val_indices, test_indices = [], [], []
    for i in trange(len(dataset), desc="Building loaders"):
        example_fold = dataset[i]["fold"]
            
        if example_fold != fold:
            train_indices.append(i)
        elif example_fold == fold:
            val_indices.append(i)
        else:
            test_indices.append(i)

    if len(test_indices) == 0:
        test_indices = val_indices

    print(len(train_indices))
    print(len(val_indices))
    print(len(test_indices))

    train_set = Subset(dataset, indices=train_indices)
    val_set = Subset(dataset, indices=val_indices)
    test_set = Subset(dataset, indices=test_indices)

    return train_set, val_set, test_set