import tensorflow_datasets as tfds
from pathlib import Path
import numpy as np

data_dir = Path(__file__).resolve().parent / "data"
data_dir.mkdir(parents=True, exist_ok=True)

dataset_database, dataset_test = tfds.load(
    "sift1m",
    split=["database", "test"],
    data_dir=str(data_dir),
    download=False
)

