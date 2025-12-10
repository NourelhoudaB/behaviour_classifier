"""
Traditional Computer Vision - Feature Extraction (Binary)
Violence vs NonViolence Classification
"""
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import pickle
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
import config


class TraditionalFeatureExtractor:
    def __init__(self):
        self.img_size = config.IMG_SIZE

    def extract_hog_features(self, image):
        """Extract HOG features"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        gray = cv2.resize(gray, self.img_size)

        features, _ = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            visualize=True,
            block_norm='L2-Hys'
        )

        return features

    def extract_color_histogram(self, image, bins=32):
        """Extract color histogram features"""
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        image = cv2.resize(image, self.img_size)

        hist_features = []
        for i in range(3):
            hist = cv2.calcHist([image], [i], None, [bins], [0, 256])
            hist = hist.flatten()
            hist = hist / (hist.sum() + 1e-7)
            hist_features.extend(hist)

        return np.array(hist_features)

    def extract_lbp_features(self, image, n_points=24, radius=3):
        """Extract LBP features"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        gray = cv2.resize(gray, self.img_size)

        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')

        n_bins = n_points + 2
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))

        hist = hist.astype(float)
        hist = hist / (hist.sum() + 1e-7)

        return hist

    def extract_edge_features(self, image):
        """Extract edge features"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        gray = cv2.resize(gray, self.img_size)

        edges = cv2.Canny(gray, 100, 200)

        h, w = edges.shape
        grid_size = 8
        features = []

        for i in range(grid_size):
            for j in range(grid_size):
                y1 = i * h // grid_size
                y2 = (i + 1) * h // grid_size
                x1 = j * w // grid_size
                x2 = (j + 1) * w // grid_size

                region = edges[y1:y2, x1:x2]
                density = np.sum(region > 0) / region.size
                features.append(density)

        return np.array(features)

    def extract_all_features(self, image):
        """Extract all features and concatenate"""
        hog_feat = self.extract_hog_features(image)
        color_feat = self.extract_color_histogram(image)
        lbp_feat = self.extract_lbp_features(image)
        edge_feat = self.extract_edge_features(image)

        all_features = np.concatenate([hog_feat, color_feat, lbp_feat, edge_feat])

        return all_features

    def process_dataset(self, csv_path, output_path, feature_type='all'):
        """Process entire dataset and extract features"""
        print(f"\n🔧 Extracting {feature_type} features from {csv_path}...")

        df = pd.read_csv(csv_path)
        features_list = []
        labels_list = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {feature_type}"):
            img_path = row['image_path']
            label = row['label']
            # Convert string labels to integers if needed
            if isinstance(label, str):
                label = 1 if label.lower() == 'violence' else 0

            # Load image
            image = cv2.imread(img_path)
            if image is None:
                print(f"⚠️  Could not load {img_path}")
                continue

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Extract features
            if feature_type == 'hog':
                features = self.extract_hog_features(image)
            elif feature_type == 'color':
                features = self.extract_color_histogram(image)
            elif feature_type == 'lbp':
                features = self.extract_lbp_features(image)
            elif feature_type == 'edge':
                features = self.extract_edge_features(image)
            else:  # 'all'
                features = self.extract_all_features(image)

            features_list.append(features)
            labels_list.append(label)

        # Convert to numpy arrays
        X = np.array(features_list)
        y = np.array(labels_list)

        # Save features
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump({'features': X, 'labels': y}, f)

        print(f"✅ Saved: {output_path}")
        print(f"   Shape: {X.shape}")
        print(f"   Violence (1): {np.sum(y == 1)}")
        print(f"   NonViolence (0): {np.sum(y == 0)}")

        return X, y


def main():
    """Extract features from all datasets"""
    print("="*70)
    print("TRADITIONAL CV - FEATURE EXTRACTION (Binary)")
    print("="*70)

    extractor = TraditionalFeatureExtractor()

    processed_dir = Path(config.PROCESSED_DATA_DIR)
    features_dir = Path(config.FEATURES_DIR)
    features_dir.mkdir(exist_ok=True)

    # Extract features for train, val, and test sets
    for dataset_type in ['train', 'val', 'test']:
        csv_path = processed_dir / f'{dataset_type}.csv'

        if not csv_path.exists():
            print(f"⚠️  {csv_path} not found!")
            continue

        # Extract different feature types
        for feature_type in ['hog', 'all']:
            output_path = features_dir / f'{dataset_type}_{feature_type}_features.pkl'
            extractor.process_dataset(csv_path, output_path, feature_type)

    print("\n" + "="*70)
    print("✅ FEATURE EXTRACTION COMPLETE!")
    print("="*70)
    print("   python src/traditional_cv/train_traditional.py")


if __name__ == "__main__":
    main()