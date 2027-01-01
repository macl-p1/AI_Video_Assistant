# AI Video Assistant

Turn a video or audio recording into meeting minutes, then ask questions about what was said.

**Live app:** [video-assistant-ai.streamlit.app](https://video-assistant-ai.streamlit.app/) (password required)

![A finished meeting, with its summary on the left and the question panel on the right](docs/screenshot.png)

## Features

- Accepts a YouTube link or an uploaded video or audio file
- Writes a summary, action items, decisions and open questions
- Answers questions using only the transcript
- Can translate speech into English
- Exports to PDF and text, including Hindi
- Saves meetings so you can reopen them later

Speech is transcribed by the app itself with [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Only the transcript text is sent to OpenAI.

## Run it on your computer

You need Python 3.14, [FFmpeg](https://ffmpeg.org/download.html) and an [OpenAI API key](https://platform.openai.com/api-keys). For YouTube links, also install [Deno](https://docs.deno.com/runtime/getting_started/installation/).

```bash
git clone https://github.com/macl-p1/AI_Video_Assistant.git
cd AI_Video_Assistant
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # then add your OpenAI API key
streamlit run app.py
```

The first recording takes longer because the speech model has to download.

## Settings

Set these in `.env`, or as secrets when the app is hosted.

| Name | Purpose |
|---|---|
| `OPENAI_API_KEY` | Required. Writes the minutes and answers questions. |
| `OPENAI_DAILY_TOKEN_LIMIT` | The app stops calling OpenAI after this many tokens in a day (UTC). Default: 2,000,000. |
| `WHISPER_MODEL` | `tiny`, `base`, `small` (default), `medium`, `large` or `turbo`. Bigger models are more accurate, but slower and need more memory. `turbo` cannot translate. |
| `APP_PASSWORD` | Required when anyone else can reach the app. Without it, only your own computer can open the app. |
| `WHISPER_THREADS` | CPU threads used for transcription. Defaults to about two thirds of the CPU. |

## Host it on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and create an app from this repository, with `app.py` as the main file.
2. In **Advanced settings**, choose Python 3.14 and add these secrets:

   ```toml
   OPENAI_API_KEY = "your-key"
   APP_PASSWORD = "a-long-password"
   WHISPER_MODEL = "base"
   WHISPER_THREADS = "2"
   ```

3. Deploy.

Everyone with the password shares the same meetings and uses your OpenAI credit. Hosted storage is temporary, so download any minutes you want to keep. YouTube often blocks downloads from cloud servers; if a link fails, upload the file instead.

## Limits

- Playlists and live streams are not supported.
- PDF export covers Latin and Devanagari text. Use the text export for other scripts.
- Each question is answered on its own, without remembering the previous one.

## How it works

1. `utils/audio_processor.py` downloads or converts the recording and splits it into 10-minute parts.
2. `core/transcriber.py` turns the speech into text.
3. `core/summarize.py` and `core/extractor.py` write the minutes.
4. `core/vector_store.py` and `core/rag_engine.py` index the transcript and answer questions.

`core/pipeline.py` runs these steps, and `ui/` holds the Streamlit interface. Run the tests with `python -m unittest discover tests`.

## Credits

The Mukta font in `static/fonts/` is licensed under the [SIL Open Font License](static/fonts/OFL.txt).
