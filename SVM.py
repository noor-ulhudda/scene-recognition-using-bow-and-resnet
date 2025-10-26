import numpy as np
from sklearn.svm import LinearSVC
import pickle

def svm_classify(train_image_feats, train_labels, test_image_feats):
    print("Training Linear SVMs...")

    # Train one-vs-all classifier
    clf = LinearSVC(C=1.0, max_iter=10000)
    clf.fit(train_image_feats, train_labels)

    # Save model
    with open("svm_model.pth", "wb") as f:
        pickle.dump(clf, f)
    print("Model saved as svm_model.pth")

    # Predict on test set
    predicted_categories = clf.predict(test_image_feats)
    return np.array(predicted_categories)
