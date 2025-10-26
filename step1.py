# step1.py
import os
from get_image_paths import get_image_paths

def detect_categories(data_path):
    """Automatically detect all class folders under train/."""
    train_dir = os.path.join(data_path, "train")
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"not fond {train_dir}")
    categories = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    print("📁 Found categories:", categories)
    return categories


def load_dataset():
    # Path to the dataset folder you unzipped from drive
    data_path = "drive-download-20251026T154226Z-1-001"

    print("📂 Loading dataset from:", data_path)
    categories = detect_categories(data_path)

    train_image_paths, test_image_paths, train_labels, test_labels = get_image_paths(data_path, categories)

    print("\n✅ Dataset loaded successfully!")
    print("Total training images:", len(train_image_paths))
    print("Total testing images:", len(test_image_paths))
    print("Classes detected:", categories)

    return train_image_paths, test_image_paths, train_labels, test_labels, categories


if __name__ == "__main__":
    load_dataset()
