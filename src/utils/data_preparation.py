"""
Data Preparation and Preprocessing
"""
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import json
from tqdm import tqdm
import shutil
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
import config


class DataPreparation:
    def __init__(self, raw_data_path=None, processed_path=None):
        self.raw_data_path = Path(raw_data_path or config.RAW_DATA_DIR)
        self.processed_path = Path(processed_path or config.PROCESSED_DATA_DIR)
        self.processed_path.mkdir(parents=True, exist_ok=True)

        self.img_size = config.IMG_SIZE
        self.classes = []
        self.class_to_idx = {}

    def scan_dataset(self):
        """Scan the dataset and identify classes"""
        print("🔍 Scanning dataset...")

        # Look for class folders
        class_folders = [d for d in self.raw_data_path.iterdir()
                         if d.is_dir() and not d.name.startswith('.')]

        if not class_folders:
            print("❌ No class folders found!")
            print(f"Expected structure: {self.raw_data_path}/class1/, {self.raw_data_path}/class2/, etc.")
            return False

        self.classes = sorted([d.name for d in class_folders])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        print(f"\n✅ Found {len(self.classes)} classes:")

        # Count images per class
        for cls in self.classes:
            cls_path = self.raw_data_path / cls
            images = list(cls_path.glob('*.jpg')) + list(cls_path.glob('*.png')) + \
                     list(cls_path.glob('*.jpeg')) + list(cls_path.glob('*.bmp'))
            print(f"   - {cls}: {len(images)} images")

        return True

    def load_and_preprocess_image(self, image_path):
        """Load and preprocess a single image"""
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return None

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.img_size)
            img = img.astype(np.float32) / 255.0

            return img

        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            return None

    def create_dataset_split(self, test_size=None, val_size=None, random_state=None):
        """Create train/val/test splits"""
        test_size = test_size or config.TEST_SIZE
        val_size = val_size or config.VALIDATION_SIZE
        random_state = random_state or config.RANDOM_STATE

        print("\n📊 Creating dataset splits...")

        all_data = []

        for cls in self.classes:
            cls_path = self.raw_data_path / cls
            images = list(cls_path.glob('*.jpg')) + list(cls_path.glob('*.png')) + \
                     list(cls_path.glob('*.jpeg')) + list(cls_path.glob('*.bmp'))

            for img_path in images:
                all_data.append({
                    'path': str(img_path),
                    'class': cls,
                    'label': self.class_to_idx[cls]
                })

        df = pd.DataFrame(all_data)

        # First split: train+val and test
        train_val, test = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df['label']
        )

        # Second split: train and val
        val_size_adjusted = val_size / (1 - test_size)
        train, val = train_test_split(
            train_val, test_size=val_size_adjusted, random_state=random_state,
            stratify=train_val['label']
        )

        print(f"✅ Split created:")
        print(f"   - Training: {len(train)} images")
        print(f"   - Validation: {len(val)} images")
        print(f"   - Testing: {len(test)} images")

        return train, val, test

    def save_processed_data(self, train_df, val_df, test_df):
        """Save processed data and metadata"""
        print("\n💾 Saving processed data...")

        train_df.to_csv(self.processed_path / 'train.csv', index=False)
        val_df.to_csv(self.processed_path / 'val.csv', index=False)
        test_df.to_csv(self.processed_path / 'test.csv', index=False)

        metadata = {
            'classes': self.classes,
            'class_to_idx': self.class_to_idx,
            'num_classes': len(self.classes),
            'img_size': self.img_size,
            'train_size': len(train_df),
            'val_size': len(val_df),
            'test_size': len(test_df),
            'total_images': len(train_df) + len(val_df) + len(test_df)
        }

        with open(self.processed_path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=4)

        print("✅ Saved: train.csv, val.csv, test.csv, metadata.json")

        return metadata

    def create_sample_images(self, num_samples=5):
        """Create a sample of images for quick testing"""
        print(f"\n🖼️  Creating sample images ({num_samples} per class)...")

        sample_path = self.processed_path / 'samples'
        sample_path.mkdir(exist_ok=True)

        for cls in self.classes:
            cls_sample_path = sample_path / cls
            cls_sample_path.mkdir(exist_ok=True)

            cls_path = self.raw_data_path / cls
            images = list(cls_path.glob('*.jpg')) + list(cls_path.glob('*.png')) + \
                     list(cls_path.glob('*.jpeg'))

            for i, img_path in enumerate(images[:num_samples]):
                shutil.copy(img_path, cls_sample_path / img_path.name)

        print(f"✅ Sample images saved to: {sample_path}")

    def visualize_dataset(self, num_images=16):
        """Create a visualization of the dataset"""
        import matplotlib.pyplot as plt

        print("\n📊 Creating dataset visualization...")

        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        axes = axes.ravel()

        img_idx = 0
        for cls in self.classes:
            cls_path = self.raw_data_path / cls
            images = list(cls_path.glob('*.jpg')) + list(cls_path.glob('*.png'))

            for img_path in images[:min(3, len(images))]:
                if img_idx >= num_images:
                    break

                img = self.load_and_preprocess_image(img_path)
                if img is not None:
                    axes[img_idx].imshow(img)
                    axes[img_idx].set_title(cls, fontsize=10)
                    axes[img_idx].axis('off')
                    img_idx += 1

            if img_idx >= num_images:
                break

        for idx in range(img_idx, num_images):
            axes[idx].axis('off')

        plt.tight_layout()
        viz_path = self.processed_path / 'dataset_visualization.png'
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        print(f"✅ Visualization saved to: {viz_path}")
        plt.close()

    def run_full_preparation(self):
        """Run the complete data preparation pipeline"""
        print("=" * 60)
        print("DATA PREPARATION PIPELINE")
        print("=" * 60)

        if not self.scan_dataset():
            return False

        train_df, val_df, test_df = self.create_dataset_split()
        metadata = self.save_processed_data(train_df, val_df, test_df)
        self.create_sample_images()
        self.visualize_dataset()

        print("\n" + "=" * 60)
        print("✅ DATA PREPARATION COMPLETE!")
        print("=" * 60)
        print(f"\nDataset Summary:")
        print(f"  Classes: {', '.join(self.classes)}")
        print(f"  Total images: {metadata['total_images']}")
        print(f"  Training: {metadata['train_size']}")
        print(f"  Validation: {metadata['val_size']}")
        print(f"  Testing: {metadata['test_size']}")

        return True


def main():
    prep = DataPreparation()
    prep.run_full_preparation()


if __name__ == "__main__":
    main()