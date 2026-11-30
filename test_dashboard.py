"""Regression checks for root/subfolder launches and missing upstream artifacts."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent

class DashboardRecoveryTests(unittest.TestCase):
    def run_app(self, script, cwd):
        previous = Path.cwd()
        try:
            os.chdir(cwd)
            app = AppTest.from_file(str(script), default_timeout=120).run()
            self.assertEqual(list(app.exception), [])
            return app
        finally:
            os.chdir(previous)

    def test_root_launcher_and_all_analysis_choices(self):
        app = self.run_app(ROOT / 'streamlit_app.py', ROOT)
        self.assertEqual(len(app.tabs), 5)
        self.assertTrue(any('moon_video_detector_model.h5' in item.value for item in app.info))
        self.assertTrue(any('video training-frame dataset' in item.value for item in app.info))
        self.assertGreater(len(app.dataframe[0].value), 0)
        for choice in app.selectbox[0].options:
            with patch('streamlit.pyplot', wraps=st.pyplot) as render:
                app.selectbox[0].select(choice).run()
                self.assertEqual(render.call_count, {'Surface': 4, 'Lander': 3}.get(choice, 1), choice)
            self.assertEqual(list(app.exception), [], choice)
            self.assertFalse(any('category-specific histogram files' in item.value for item in app.info), choice)
            self.assertFalse(any('saved category data could not be displayed' in item.value for item in app.warning), choice)
        for metric in app.selectbox[1].options:
            app.selectbox[1].select(metric).run()
            self.assertEqual(list(app.exception), [], metric)
        self.assertEqual(list(app.error), [])

    def test_nested_entry_from_unrelated_working_directory(self):
        app = self.run_app(ROOT / 'Moon Landing Images and Forum Reviews' / 'App.py', ROOT.parent)
        self.assertEqual(len(app.tabs), 5)
        self.assertGreater(len(app.dataframe[0].value), 0)
        self.assertFalse(any('Sample image is not included' in item.value for item in app.info))

if __name__ == '__main__':
    unittest.main()
