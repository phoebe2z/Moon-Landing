import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from video_inference import extract_video_frames, predict_frames, preprocess_frame

ROOT = Path(__file__).resolve().parent


class VideoUpdateTests(unittest.TestCase):
    def test_color_and_scaling_match_training(self):
        frame = np.zeros((12, 20, 3), np.uint8)
        frame[:, :, 2] = 255  # OpenCV red must become RGB red.
        rgb = preprocess_frame(frame)
        self.assertEqual(rgb.shape, (224, 224, 3))
        np.testing.assert_allclose(rgb[0, 0], [1, 0, 0])
        self.assertEqual(rgb.dtype, np.float32)

    def test_video_sampling_reaches_end_and_invalid_video_is_handled(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / 'test.mp4'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            for intensity in range(0, 240, 20):
                writer.write(np.full((64, 64, 3), intensity, np.uint8))
            writer.release()
            frames, note = extract_video_frames(path, max_frames=3)
            self.assertEqual(len(frames), 3)
            self.assertIn('Uniformly', note)
            self.assertLess(frames[0].mean(), .05)
            self.assertGreater(frames[-1].mean(), .8)
            bad = Path(folder) / 'bad.mp4'
            bad.write_bytes(b'not a video')
            with self.assertRaisesRegex(ValueError, 'could not be opened'):
                extract_video_frames(bad)

    def test_original_model_loads_and_predicts(self):
        from tensorflow.keras.models import load_model
        model = load_model(ROOT / 'moon_video_detector_model.h5', compile=False)
        frames = np.stack([preprocess_frame(np.full((64, 64, 3), v, np.uint8)) for v in [0, 255]])
        scores, mean = predict_frames(model, frames)
        self.assertEqual(scores.shape, (2,))
        self.assertTrue(0 <= mean <= 1)

    def test_uploaded_video_runs_in_dashboard(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / 'upload.mp4'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            for value in [20, 80, 160, 220]:
                writer.write(np.full((64, 64, 3), value, np.uint8))
            writer.release()
            raw = path.read_bytes()
            upload = SimpleNamespace(size=len(raw), getvalue=lambda: raw)
            with patch('streamlit.file_uploader', return_value=upload):
                app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=180).run()
                button = next(item for item in app.button if item.label == 'Analyze video')
                button.click().run(timeout=180)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(list(app.error), [])
            self.assertTrue(any('Model prediction:' in item.value for item in app.success))
            self.assertTrue(any('4 frames analyzed.' in item.value for item in app.caption))

    def test_original_dataset_and_split_overlap(self):
        df = pd.read_csv(ROOT / 'video_frame_features.csv')
        self.assertEqual(df.groupby(['Split', 'Label']).size().to_dict(),
                         {('train', 'Fake'): 90, ('train', 'Real'): 1407, ('val', 'Fake'): 48, ('val', 'Real'): 335})
        train = set(df.loc[df.Split == 'train', 'SHA256'])
        self.assertEqual(df.loc[df.Split == 'val', 'SHA256'].isin(train).sum(), 383)

    def test_dashboard_and_all_histograms(self):
        app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=120).run()
        self.assertEqual(list(app.exception), [])
        self.assertEqual(len(app.tabs), 5)
        self.assertFalse(any('not included' in msg.value for msg in app.info))
        self.assertTrue(any('383 validation frames' in msg.value for msg in app.warning))
        self.assertTrue(any(button.label == 'Download frame measurements' for button in app.get('download_button')))
        for choice in app.selectbox[0].options:
            with patch('streamlit.pyplot', wraps=st.pyplot) as render:
                app.selectbox[0].select(choice).run()
                self.assertEqual(render.call_count, {'Surface': 4, 'Lander': 3}.get(choice, 1) + 4)
            self.assertEqual(list(app.exception), [], choice)
        app.selectbox[2].select('val').run()
        self.assertEqual(list(app.exception), [])
        self.assertTrue(any('Fake: 48 frames' in item.value for item in app.caption))
        previous = Path.cwd()
        try:
            os.chdir(ROOT.parent)
            nested = AppTest.from_file(str(ROOT / 'Moon Landing Images and Forum Reviews/App.py'), default_timeout=120).run()
            self.assertEqual(list(nested.exception), [])
        finally:
            os.chdir(previous)


if __name__ == '__main__':
    unittest.main()
