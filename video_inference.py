"""Inference contract recovered from VideoDetection.ipynb, not MobileNet defaults."""
import cv2
import numpy as np


def preprocess_frame(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_NEAREST).astype('float32') / 255.0


def extract_video_frames(path, max_frames=50):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened():
            raise ValueError('The uploaded video could not be opened.')
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if np.isfinite(count) and count >= 1:
            indices = np.unique(np.linspace(0, int(count)-1, min(int(count), max_frames), dtype=int))
            for index in indices:
                if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                    raise ValueError('This video does not support seeking. Please re-encode it as MP4.')
                ok, frame = cap.read()
                if ok:
                    frames.append(preprocess_frame(frame))
            sampling = 'Uniformly spaced sampling across the reported video duration'
        else:
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(preprocess_frame(frame))
            sampling = 'Duration unavailable: sampled the first decodable frames only'
    finally:
        cap.release()
    if not frames:
        raise ValueError('The video contains no decodable frames.')
    return np.stack(frames), sampling


def predict_frames(model, frames):
    if tuple(model.input_shape[1:]) != (224, 224, 3) or tuple(model.output_shape[1:]) != (1,):
        raise ValueError('Expected the original 224×224 RGB, one-sigmoid-output video model.')
    values = np.asarray(model.predict(frames, batch_size=16, verbose=0))
    if values.shape != (len(frames), 1):
        raise ValueError('Expected one model score per frame.')
    scores = values[:, 0]
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Model returned invalid scores.')
    return scores, float(np.mean(scores))
