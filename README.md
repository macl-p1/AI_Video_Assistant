# AI Video Assistant

Turns a video or audio recording into meeting minutes: a summary, action items, decisions and open questions. You can then ask questions about what was said, and download everything as PDF or text.

Speech is transcribed on your computer with [faster-whisper](https://github.com/SYSTRAN/faster-whisper). The transcript text is sent to OpenAI to write the minutes and answer questions.

## Set up

You need Python 3.14, [FFmpeg](https://ffmpeg.org/download.html) and an OpenAI API key. Install [Deno](https://docs.deno.com/runtime/getting_started/installation/) too if you want YouTube links to work reliably.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then add your OpenAI API key
```

## Run

```bash
streamlit run app.py
```

The first recording takes longer, because the Whisper model has to download. If your computer runs short of memory, choose a smaller `WHISPER_MODEL` in `.env`.

Meetings are saved in `data/` and their search indexes in `vector_db/`. The app has no login, so it only accepts connections from your own computer.

## Limits

- Playlists and live streams are not supported.
- PDF export covers Latin and Devanagari (Hindi) text. Use the text download for other scripts.
- Chat answers each question separately and does not remember the previous one.

## Code

| Path | What it does |
|---|---|
| `app.py`, `ui/` | Streamlit interface |
| `core/pipeline.py` | Runs the steps from recording to minutes |
| `core/` | Transcription, summary, extraction and question answering |
| `utils/` | Audio preparation, saved meetings and export |
| `tests/` | `python -m unittest discover tests` |

The Mukta font in `static/fonts/` is under the SIL Open Font License.
