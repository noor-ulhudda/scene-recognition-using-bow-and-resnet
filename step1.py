# Roll Number: BSXX000N
# Name: Your Name
# Assignment: 03

import os

def get_image_paths(dataset_path, categories):
    """
    Reads image file paths and corresponding labels for training and testing sets.
    
    Args:
        dataset_path (str): path to the dataset directory.
                            It must have two subfolders: 'train' and 'test'.
        categories (list): list of class names (same as folder names).
    
    Returns:
        train_image_paths (list of str)
        test_image_paths (list of str)
        train_labels (list of str)
        test_labels (list of str)
    """

    train_image_paths = []
    test_image_paths = []
    train_labels = []
    test_labels = []

    # iterate through all category folders
    for category in categories:
        # train set
        train_folder = os.path.join(dataset_path, 'train', category)
        if os.path.isdir(train_folder):
            for img_file in os.listdir(train_folder):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    train_image_paths.append(os.path.join(train_folder, img_file))
                    train_labels.append(category)

        # test set
        test_folder = os.path.join(dataset_path, 'test', category)
        if os.path.isdir(test_folder):
            for img_file in os.listdir(test_folder):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    test_image_paths.append(os.path.join(test_folder, img_file))
                    test_labels.append(category)

    return train_image_paths, test_image_paths, train_labels, test_labels


# Example usage (you can remove this before submission)
if __name__ == "__main__":
    categories = [
        'bedroom', 'coast', 'forest', 'highway', 'insidecity',
        'kitchen', 'livingroom', 'mountain', 'office', 'opencountry',
        'street', 'suburb', 'tallbuilding', 'industrial', 'store'
    ]
    dataset_path = "path_to_your_dataset_folder"  # e.g. "./15-Scene"
    train_paths, test_paths, train_labels, test_labels = get_image_paths(dataset_path, categories)
    print("Train images:", len(train_paths))
    print("Test images:", len(test_paths))
