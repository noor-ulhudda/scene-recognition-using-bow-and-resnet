#This function will predict the category for every test image by finding
#the training image with most similar features. Instead of 1 nearest
#neighbor, you can vote based on k nearest neighbors which will increase
#performance (although you need to pick a reasonable value for k).

# image_feats is an N x d matrix, where d is the dimensionality of the
#  feature representation.
# train_labels is an N x 1 cell array, where each entry is a string
#  indicating the ground truth category for each training image.
# test_image_feats is an M x d matrix, where d is the dimensionality of the
#  feature representation. You can assume M = N unless you've modified the
#  starter code.
# predicted_categories is an M x 1 cell array, where each entry is a string
#  indicating the predicted category for each test image.
import numpy as np
from scipy.spatial.distance import cdist
from collections import Counter

def nearest_neighbor_classify(train_image_feats, train_labels, test_image_feats, k=3):
    print(f"Running KNN classifier with k={k}...")

    train_image_feats = np.array(train_image_feats)
    test_image_feats = np.array(test_image_feats)

    # Compute pairwise L2 distances between test and train features
    dists = cdist(test_image_feats, train_image_feats, 'euclidean')

    predicted_categories = []
    for i in range(len(test_image_feats)):
        # Find k nearest neighbors (smallest distances)
        nearest_idxs = np.argsort(dists[i])[:k]
        nearest_labels = [train_labels[j] for j in nearest_idxs]

        # Majority vote
        most_common = Counter(nearest_labels).most_common(1)[0][0]
        predicted_categories.append(most_common)

    return np.array(predicted_categories)
