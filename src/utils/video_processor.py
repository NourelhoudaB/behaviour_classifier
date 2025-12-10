"""
Video Processing Utilities
"""
import cv2
import numpy as np


def extract_frames_uniform(video_path, num_frames=16, target_size=(224, 224)):
    """Extract frames uniformly from video"""
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames < 1:
            return None

        # Calculate frame indices
        if total_frames < num_frames:
            frame_indices = np.linspace(0, max(total_frames-1, 0), num_frames, dtype=int)
        else:
            frame_indices = np.linspace(0, total_frames-1, num_frames, dtype=int)

        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, target_size)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)

        cap.release()

        # Pad if necessary
        while len(frames) < num_frames:
            if len(frames) > 0:
                frames.append(frames[-1].copy())
            else:
                frames.append(np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8))

        return np.array(frames[:num_frames])
    except Exception as e:
        print(f"Error extracting frames from {video_path}: {e}")
        return None


def analyze_video(video_path):
    """Extract video metadata"""
    try:
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            return None

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        metadata = {
            'fps': int(fps) if fps > 0 else 30,
            'frame_count': int(frame_count) if frame_count > 0 else 0,
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': int(frame_count / fps) if fps > 0 and frame_count > 0 else 0
        }

        cap.release()
        return metadata
    except Exception as e:
        return None