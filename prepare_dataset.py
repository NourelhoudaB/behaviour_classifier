import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Configuration
PROJECT_ROOT = Path(__file__).parent  # Script is in project root
FRAMES_DIR = PROJECT_ROOT / "data" / "frames"  # Frames extracted from videos
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Create processed directory if it doesn't exist
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def collect_image_paths(frames_dir):
    """
    Collect all image paths from the frames directory.
    Assumes structure: data/frames/violence/ and data/frames/nonviolence/
    """
    image_data = []

    # Check if directory exists
    if not frames_dir.exists():
        print(f"❌ Directory not found: {frames_dir}")
        print(f"Please run extract_frames.py first to extract frames from videos!")
        print(f"Expected structure after extraction:")
        print(f"  {frames_dir}/violence/")
        print(f"  {frames_dir}/nonviolence/")
        return pd.DataFrame()

    # Look for subdirectories (each subdirectory is a class)
    for class_dir in frames_dir.iterdir():
        if class_dir.is_dir():
            label = class_dir.name
            print(f"📁 Found class: {label}")

            # Collect all images in this class
            for img_path in class_dir.glob("*.*"):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    image_data.append({
                        'image_path': str(img_path.absolute()),
                        'label': label
                    })

    return pd.DataFrame(image_data)


def main():
    print("=" * 70)
    print("DATASET PREPARATION")
    print("=" * 70)

    # Collect all images
    df = collect_image_paths(FRAMES_DIR)

    if df.empty:
        print("\n❌ No frames found!")
        print("\nPlease run: python extract_frames.py")
        print("\nThis will extract frames from your videos in:")
        print(f"  data/raw/violence/")
        print(f"  data/raw/non violence/")
        print("\nAnd save frames to:")
        print(f"  data/frames/violence/")
        print(f"  data/frames/non violence/")
        return

    print(f"\n✅ Found {len(df)} images")
    print(f"\nClass distribution:")
    print(df['label'].value_counts())

    # Split into train/val/test (70/15/15)
    train_df, temp_df = train_test_split(
        df, test_size=0.3, random_state=42, stratify=df['label']
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=42, stratify=temp_df['label']
    )

    print(f"\n📊 Split sizes:")
    print(f"  Train: {len(train_df)} images")
    print(f"  Val:   {len(val_df)} images")
    print(f"  Test:  {len(test_df)} images")

    # Save CSV files
    train_path = PROCESSED_DIR / "train.csv"
    val_path = PROCESSED_DIR / "val.csv"
    test_path = PROCESSED_DIR / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\n✅ CSV files created:")
    print(f"  📄 {train_path}")
    print(f"  📄 {val_path}")
    print(f"  📄 {test_path}")

    print("\n" + "=" * 70)
    print("Next steps:")
    print("  1. python src/traditional_cv/feature_extraction.py")
    print("  2. python src/traditional_cv/train.py")
    print("=" * 70)


if __name__ == "__main__":
    main()