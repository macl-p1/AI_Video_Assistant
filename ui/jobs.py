import os
import re
import shutil
import tempfile
import threading
import traceback

from openai import OpenAIError
from pydub.exceptions import CouldntDecodeError
from yt_dlp.utils import DownloadError

from core.llm import TokenLimitError
from core.pipeline import analyze_meeting, transcribe_source


class Job:
    """Processes one recording in a background thread.

    Streamlit reruns the page on every click, which would interrupt the work
    if it ran in the page itself.
    """

    def __init__(self, name: str, translate: bool, link: str = "", upload=None):
        self.name = name
        self.stage = "audio"
        self.fraction = 0.0
        self.error = ""
        self.meeting_id = ""
        self.done = False

        self._translate = translate
        self._link = link
        self._folder = ""
        if upload is not None:
            self._folder = tempfile.mkdtemp(prefix="video-assistant-")
            extension = os.path.splitext(upload.name)[1]
            self._link = os.path.join(self._folder, "recording" + extension)
            with open(self._link, "wb") as f:
                shutil.copyfileobj(upload, f)

        threading.Thread(target=self._run, daemon=True).start()

    def _report(self, stage: str, fraction: float) -> None:
        self.stage, self.fraction = stage, fraction

    def _run(self) -> None:
        try:
            meeting = transcribe_source(
                self._link, self.name, self._translate, self._report
            )
            self.meeting_id = meeting["id"]
            self._report("analyze", 0)
            analyze_meeting(meeting, self._report)
        except Exception as e:
            traceback.print_exc()
            self.error = explain(e)
        finally:
            if self._folder:
                shutil.rmtree(self._folder, ignore_errors=True)
            self.done = True


def explain(error: Exception) -> str:
    """Turn an exception into a message that says what to do next."""
    if isinstance(error, DownloadError):
        reason = re.sub(r"\x1b\[[0-9;]*m", "", str(error)).removeprefix("ERROR: ")
        return f"The video could not be downloaded. Check the link. ({reason})"
    if isinstance(error, CouldntDecodeError):
        return "This file could not be read. Try converting it to MP3 or MP4."
    if isinstance(error, ValueError):
        # Drop the temporary file path, which means nothing to the user
        return re.sub(r" in: /.*$", " in this file.", str(error))
    if isinstance(error, TokenLimitError):
        return str(error)
    if isinstance(error, OpenAIError):
        return (
            "OpenAI could not be reached or refused the request. Check your "
            f"connection, API key and credit. ({type(error).__name__})"
        )
    return f"Something went wrong: {error}"
