import cv2
import numpy as np
import pickle
from sklearn.cluster import KMeans
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import os
import random

def build_vocabulary(image_paths, vocab_size):
    sift = cv2.SIFT_create()
    all_features = []

    print("Extracting SIFT features from images...")

    # Loop through images and extract SIFT descriptors
    for path in image_paths:
        try:
            img = Image.open(path).convert('L')
            img.thumbnail((300, 300), Image.ANTIALIAS)
            img = np.array(img)
            kp, des = sift.detectAndCompute(img, None)

            # Randomly sample s descriptors (s = 200, 300, or 400)
            if des is not None:
                s = min(300, len(des))  # you can change 300 → 200 or 400
                sampled_des = des[random.sample(range(len(des)), s)]
                all_features.append(sampled_des)
        except:
            print(f"Failed to process image: {path}")
            continue

    # Combine all descriptors into a single big array
    all_features = np.vstack(all_features)
    print(f"Total descriptors collected: {all_features.shape}")

    # Perform K-Means clustering
    print(f"Clustering into {vocab_size} visual words...")
    kmeans = KMeans(n_clusters=vocab_size, random_state=0, verbose=1)
    kmeans.fit(all_features)

    vocab = kmeans.cluster_centers_
    print(f"Vocabulary shape: {vocab.shape}")

    # Save vocabulary
    filename = f'vocab_size_{vocab_size}.pkl'
    with open(filename, 'wb') as f:
        pickle.dump(vocab, f)
    print(f"Vocabulary saved to {filename}")

    return vocab


def get_bags_of_sifts(image_paths, vocab_file='vocab_size_200.pkl'):
    sift = cv2.SIFT_create()
    
    # Load saved vocabulary
    with open(vocab_file, 'rb') as f:
        vocab = pickle.load(f)
    vocab_size = vocab.shape[0]
    print(f"Loaded vocabulary from {vocab_file}, size = {vocab_size}")

    image_feats = []

    for path in image_paths:
        try:
            img = Image.open(path).convert('L')
            img.thumbnail((300, 300), Image.ANTIALIAS)
            img = np.array(img)
            kp, des = sift.detectAndCompute(img, None)

            if des is None:
                image_feats.append(np.zeros(vocab_size))
                continue

            # Randomly sample up to 400 descriptors
            s = min(400, len(des))
            des = des[random.sample(range(len(des)), s)]

            # Compute distances between descriptors and vocab centers
            distances = cdist(des, vocab, metric='euclidean')  # L2 distance

            # Assign each descriptor to nearest visual word
            nearest = np.argmin(distances, axis=1)

            # Build histogram
            hist, _ = np.histogram(nearest, bins=np.arange(vocab_size+1))
            
            # Normalize histogram (L2 norm)
            hist = hist.astype(float)
            hist /= np.linalg.norm(hist) + 1e-7

            image_feats.append(hist)
        except:
            print(f"Failed to process {path}")
            image_feats.append(np.zeros(vocab_size))

    image_feats = np.array(image_feats)
    print(f"Generated BOW features shape: {image_feats.shape}")

    # Save the BoW feature matrix for later classifier use
    with open('BOW_features.pkl', 'wb') as f:
        pickle.dump(image_feats, f)
    print("Saved BoW features to BOW_features.pkl")

    return image_feats


# === Visualization functions === #

def plot_histogram(hist, vocab_size, out_path='histogram.png'):
    plt.figure(figsize=(10,4))
    plt.bar(np.arange(vocab_size), hist, color='gray')
    plt.title('Bag of Visual Words Histogram')
    plt.xlabel('Visual Word Index')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Histogram saved to {out_path}")


def visualize_sift_keypoints(image_path, out_path='sift_keypoints.png'):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()
    kp = sift.detect(gray, None)
    img_kp = cv2.drawKeypoints(gray, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.imwrite(out_path, img_kp)
    print(f"SIFT keypoints saved to {out_path}")
