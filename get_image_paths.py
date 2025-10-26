import os

def get_image_paths(data_path, categories):
    train_image_paths = []
    test_image_paths = []
    train_labels = []
    test_labels = []

    train_dir = os.path.join(data_path, "train")
    test_dir = os.path.join(data_path, "test")

    for cat in categories:
        train_cat_dir = os.path.join(train_dir, cat)
        test_cat_dir = os.path.join(test_dir, cat)

        # collect train images
        if os.path.exists(train_cat_dir):
            for f in os.listdir(train_cat_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    train_image_paths.append(os.path.join(train_cat_dir, f))
                    train_labels.append(cat)

        # collect test images
        if os.path.exists(test_cat_dir):
            for f in os.listdir(test_cat_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    test_image_paths.append(os.path.join(test_cat_dir, f))
                    test_labels.append(cat)

    print("Train images:", len(train_image_paths))
    print("Test images:", len(test_image_paths))
    return train_image_paths, test_image_paths, train_labels, test_labels
import os

def get_image_paths(data_path, categories):
    train_image_paths = []
    test_image_paths = []
    train_labels = []
    test_labels = []

    train_dir = os.path.join(data_path, "train")
    test_dir = os.path.join(data_path, "test")

    for cat in categories:
        train_cat_dir = os.path.join(train_dir, cat)
        test_cat_dir = os.path.join(test_dir, cat)

        # collect train images
        if os.path.exists(train_cat_dir):
            for f in os.listdir(train_cat_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    train_image_paths.append(os.path.join(train_cat_dir, f))
                    train_labels.append(cat)

        # collect test images
        if os.path.exists(test_cat_dir):
            for f in os.listdir(test_cat_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    test_image_paths.append(os.path.join(test_cat_dir, f))
                    test_labels.append(cat)

    print("Train images:", len(train_image_paths))
    print("Test images:", len(test_image_paths))
    return train_image_paths, test_image_paths, train_labels, test_labels
