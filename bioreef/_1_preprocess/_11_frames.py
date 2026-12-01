"""Decode a video into (frame_id, BGR frame), in memory."""

import cv2


class VideoFrames:
    """Iterate a video's frames as (frame_id, BGR ndarray), frame_id counting from 0."""

    def __init__(self, video_path: str):
        # OzFish clips are MJPEG: the default backend on Windows (MSMF) fails silently on them.
        self.cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {video_path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def __len__(self):
        return self.total_frames

    def __iter__(self):
        i = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield i, frame
            i += 1
        self.cap.release()
