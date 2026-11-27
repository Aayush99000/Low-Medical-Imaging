'''External test sets: the same task as a training dataset, from another hospital and population.

Images are cached once per external set (extract_features.py --external); external_task picks one test image per
patient / lesion and its label for the training dataset whose probes are evaluated (probe_curves.py --external).

  nih (NIH ChestX-ray14, official test split; slurm/download_external.sbatch). Labels are mined from the reports.
    chexpert  -> Effusion vs every other finding (as CheXpert counts blank as negative).
    pneumonia -> Pneumonia vs No Finding (the Kermany normal / pneumonia task, but adult rather than paediatric).
  bcn (BCN20000: the Hospital Clinic Barcelona images of the ISIC 2019 training set, dermoscopy).
    ham10000  -> the seven HAM10000 classes (ISIC 2019 labels HAM akiec as AK). SCC has no HAM10000 class and is dropped.
'''
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from src.data.HAM10000_dataset import HAM10000_CLASSES

EXTERNAL_SETS = {"pneumonia": ["nih"], "chexpert": ["nih"], "ham10000": ["bcn"]}
EXTERNAL_ROOTS = {"nih": "NIH_ChestXray14", "bcn": "BCN20000_Dataset"}
ISIC_TO_HAM = {"AK": "akiec", "BCC": "bcc", "BKL": "bkl", "DF": "df", "MEL": "mel", "NV": "nv", "VASC": "vasc"}


def _nih_table(root: str) -> pd.DataFrame:
    df = pd.read_csv(Path(root) / "Data_Entry_2017_v2020.csv")
    test = set(Path(root, "test_list.txt").read_text().split())
    df = df[df["Image Index"].isin(test)].copy()
    df["path"] = [str(Path(root, "images", f)) for f in df["Image Index"]]
    df["findings"] = df["Finding Labels"].str.split("|")
    df["group"] = df["Patient ID"].astype(str)
    return df


def _bcn_table(root: str) -> pd.DataFrame:
    meta = pd.read_csv(Path(root) / "ISIC_2019_Training_Metadata.csv")
    gt = pd.read_csv(Path(root) / "ISIC_2019_Training_GroundTruth.csv")
    df = meta[meta["lesion_id"].astype(str).str.startswith("BCN_")].merge(gt, on="image")
    df["diagnosis"] = df[list(gt.columns[1:])].idxmax(axis=1)
    df["path"] = [str(Path(root, "images", f"{i}.jpg")) for i in df["image"]]
    df["group"] = df["lesion_id"]
    return df


def external_images(name: str, root: str = None) -> List[str]:
    """Every image of an external set, in a fixed order (what extract_features.py --external caches)."""
    root = root or EXTERNAL_ROOTS[name]
    df = _nih_table(root) if name == "nih" else _bcn_table(root)
    return sorted(df["path"])


def external_task(name: str, dataset: str, root: str = None, seed: int = 42) -> Tuple[List[str], np.ndarray, Dict]:
    """
    Test images and labels of external set `name` for the probes trained on `dataset`: one image per patient (nih) or
    lesion (bcn), so the test cases are independent. A patient with any positive image is positive and contributes a
    random positive image; otherwise a random eligible negative image.
    """
    root = root or EXTERNAL_ROOTS[name]
    if name == "nih":
        df = _nih_table(root)
        if dataset == "chexpert":
            finding, eligible = "Effusion", np.ones(len(df), dtype=bool)
        elif dataset == "pneumonia":
            finding, eligible = "Pneumonia", df["findings"].map(lambda f: f == ["No Finding"]).values
        else:
            raise ValueError(f"nih has no task for {dataset}")
        df["label"] = df["findings"].map(lambda f: int(finding in f))
        df = df[eligible | (df["label"] == 1)]
        df["patient_label"] = df.groupby("group")["label"].transform("max")
        df = df[df["label"] == df["patient_label"]]
        classes = ["No Finding" if dataset == "pneumonia" else f"no {finding}", finding]
    elif name == "bcn":
        if dataset != "ham10000":
            raise ValueError(f"bcn has no task for {dataset}")
        df = _bcn_table(root)
        df = df[df["diagnosis"].isin(ISIC_TO_HAM)].copy()
        df["label"] = df["diagnosis"].map(lambda d: HAM10000_CLASSES.index(ISIC_TO_HAM[d]))
        classes = list(HAM10000_CLASSES)
    else:
        raise ValueError(f"unknown external set {name}")
    df = df.sample(frac=1.0, random_state=seed).drop_duplicates("group").sort_values("path")
    counts = {classes[c]: int(n) for c, n in df["label"].value_counts().sort_index().items()}
    info = {"external": name, "dataset": dataset, "n_test": len(df), "n_groups": int(df["group"].nunique()),
            "class_counts": counts}
    return df["path"].tolist(), df["label"].to_numpy(dtype=np.int64), info
