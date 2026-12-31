"""Fast checks that need no network, API key or Whisper model.

Run with: python -m unittest discover tests
"""

import os
import tempfile
import unittest
from types import SimpleNamespace as Fake
from unittest.mock import patch

from pydub.generators import Sine

from core import pipeline, transcriber
from ui.jobs import explain
from utils import exporter, storage


class TempFolderTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)


class StorageTest(TempFolderTest):
    def test_save_list_delete(self):
        meeting = storage.new_meeting("call.mp4", "नमस्ते")
        storage.save_meeting(meeting)
        self.assertEqual(storage.list_meetings(), [meeting])
        storage.delete_meeting(meeting["id"])
        self.assertEqual(storage.list_meetings(), [])

    def test_damaged_file_is_skipped(self):
        os.makedirs(storage.MEETINGS_DIR)
        with open(os.path.join(storage.MEETINGS_DIR, "a" * 12 + ".json"), "w") as f:
            f.write("{")
        self.assertEqual(storage.list_meetings(), [])

    def test_id_cannot_leave_the_folder(self):
        with self.assertRaises(ValueError):
            storage.load_meeting("../../secret")


class ExporterTest(unittest.TestCase):
    def setUp(self):
        self.meeting = storage.new_meeting("call.mp4", "नमस्ते everyone")
        self.meeting |= {"title": "Launch: वेबसाइट", "summary": "- **Monday** launch"}

    def test_text(self):
        text = exporter.to_txt(self.meeting)
        self.assertIn("SUMMARY\n• Monday launch", text)
        self.assertNotIn("DECISIONS", text)

    def test_pdf_and_file_name(self):
        self.assertTrue(exporter.to_pdf(self.meeting).startswith(b"%PDF-"))
        self.assertEqual(exporter.file_name(self.meeting, "pdf"), "launch-वेबसाइट.pdf")


class PipelineTest(TempFolderTest):
    def setUp(self):
        super().setUp()
        Sine(440).to_audio_segment(duration=2000).export("call.mp3").close()

    def test_transcript_is_saved_and_only_the_original_is_kept(self):
        with patch("core.transcriber.transcribe_chunk", return_value="Hello"):
            meeting = pipeline.transcribe_source("call.mp3")
        self.assertEqual(storage.load_meeting(meeting["id"])["transcript"], "Hello")
        self.assertEqual(sorted(os.listdir()), ["call.mp3", "data"])

    def test_silence_is_an_error(self):
        with patch("core.transcriber.transcribe_chunk", return_value=""):
            with self.assertRaisesRegex(ValueError, "No speech"):
                pipeline.transcribe_source("call.mp3")
        self.assertEqual(os.listdir(), ["call.mp3"])


class ProgressTest(unittest.TestCase):
    def test_fraction_grows_across_chunks(self):
        class Model:
            def transcribe(self, path, **options):
                pieces = [Fake(text=" a", end=5), Fake(text=" b", end=10.2)]
                return iter(pieces), Fake(duration=10)

        seen = []
        with patch("core.transcriber.load_model", return_value=Model()):
            text = transcriber.transcribe_all(["1.wav", "2.wav"], False, seen.append)
        self.assertEqual(text, "a b a b")
        self.assertEqual(seen, [0, 0.25, 0.5, 0.5, 0.75, 1, 1])


class ExplainTest(unittest.TestCase):
    def test_temporary_path_is_hidden(self):
        error = ValueError("No audio track found in: /tmp/x/recording.mp4")
        self.assertEqual(explain(error), "No audio track found in this file.")


if __name__ == "__main__":
    unittest.main()
