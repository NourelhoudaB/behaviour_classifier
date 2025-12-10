import cv2
import os
from pathlib import Path
from tqdm import tqdm

# Configuration
PROJECT_ROOT = Path(__file__).parent
VIDEO_DIR = PROJECT_ROOT / "data" / "raw"
FRAMES_DIR = PROJECT_ROOT / "data" / "frames"

# Frame extraction settings
FRAME_RATE = 5  # Extract 1 frame every N frames (5 = ~6 fps for 30fps video)
MAX_FRAMES_PER_VIDEO = 50  # Limit frames per video to avoid too much data


def extract_frames_from_video(video_path, output_dir, frame_rate=5, max_frames=50):
    """
    Extract frames from a video file.

    Args:
        video_path: Path to video file
        output_dir: Directory to save frames
        frame_rate: Extract 1 frame every N frames
        max_frames: Maximum number of frames to extract per video
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path.name}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_count = 0
    extracted_count = 0
    video_name = video_path.stem

    while cap.isOpened() and extracted_count < max_frames:
        ret, frame = cap.read()

        if not ret:
            break

        # Extract frame at specified intervals
        if frame_count % frame_rate == 0:
            frame_filename = f"{video_name}_frame_{extracted_count:04d}.jpg"
            frame_path = output_dir / frame_filename
            cv2.imwrite(str(frame_path), frame)
            extracted_count += 1

        frame_count += 1

    cap.release()
    return extracted_count


def main():
    print("=" * 70)
    print("VIDEO TO FRAMES EXTRACTION")
    print("=" * 70)
    print(f"Frame rate: Extract 1 frame every {FRAME_RATE} frames")
    print(f"Max frames per video: {MAX_FRAMES_PER_VIDEO}")
    print("=" * 70)

    # Check if video directory exists
    if not VIDEO_DIR.exists():
        print(f"❌ Directory not found: {VIDEO_DIR}")
        return

    # Video extensions to look for
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']

    # Process each class directory
    total_videos = 0
    total_frames = 0

    for class_dir in VIDEO_DIR.iterdir():
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        print(f"\n📁 Processing class: {class_name}")

        # Create output directory for this class
        output_class_dir = FRAMES_DIR / class_name
        output_class_dir.mkdir(parents=True, exist_ok=True)

        # Find all videos in this class
        videos = []
        for ext in video_extensions:
            videos.extend(list(class_dir.glob(f"*{ext}")))

        if not videos:
            print(f"   ⚠️  No videos found in {class_dir}")
            continue

        print(f"   Found {len(videos)} videos")

        # Extract frames from each video
        class_frames = 0
        for video_path in tqdm(videos, desc=f"   Extracting {class_name}"):
            frames_extracted = extract_frames_from_video(
                video_path,
                output_class_dir,
                frame_rate=FRAME_RATE,
                max_frames=MAX_FRAMES_PER_VIDEO
            )
            class_frames += frames_extracted

        print(f"   ✅ Extracted {class_frames} frames from {len(videos)} videos")
        total_videos += len(videos)
        total_frames += class_frames

    print("\n" + "=" * 70)
    print("✅ EXTRACTION COMPLETE")
    print("=" * 70)
    print(f"Total videos processed: {total_videos}")
    print(f"Total frames extracted: {total_frames}")
    print(f"Frames saved to: {FRAMES_DIR}")

    print("\n" + "=" * 70)
    print("Next steps:")
    print("  1. python prepare_dataset.py")
    print("  2. python src/traditional_cv/feature_extraction.py")
    print("  3. python src/traditional_cv/train.py")
    print("=" * 70)


if __name__ == "__main__":
    main()