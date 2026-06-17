from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.ml import train_model


if __name__ == "__main__":
    dataset_path = BASE_DIR / "dataset" / "dataset.csv"
    train_model(dataset_path)
    print("Model training completed.")
