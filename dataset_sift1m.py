from pathlib import Path

import tensorflow_datasets as tfds

data_dir = Path(__file__).resolve().parent / "data"
data_dir.mkdir(parents=True, exist_ok=True)

# Download and prepare the dataset. TFDS caches the result in data_dir.
builder = tfds.builder("sift1m", data_dir=str(data_dir))
builder.download_and_prepare()

print("Downloaded and prepared sift1m in", data_dir)
