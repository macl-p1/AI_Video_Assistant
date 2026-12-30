import os

import whisper

# Whisper model size: tiny, base, small, medium, large or turbo
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

_model = None


def load_model() -> whisper.Whisper:
    """Load the Whisper model on first use and reuse it afterwards.

    Returns:
        The model named by WHISPER_MODEL.
    """
    global _model

    if _model is None:
        print(f"Loading Whisper model '{WHISPER_MODEL}'...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded successfully")

    return _model


def transcribe_chunk(chunk_path: str, translate: bool = False) -> str:
    """Transcribe a single audio file.

    Args:
        chunk_path: Path of the audio file.
        translate: If True, translate the speech into English instead of
            transcribing it in the spoken language.

    Returns:
        The transcript text, without surrounding spaces.
    """
    model = load_model()
    task = "translate" if translate else "transcribe"
    result = model.transcribe(chunk_path, task=task)
    return result["text"].strip()


def transcribe_all(chunks: list, translate: bool = False) -> str:
    """Transcribe audio chunks in order and join them into one transcript.

    Args:
        chunks: Audio file paths, in playback order.
        translate: If True, translate the speech into English.

    Returns:
        The full transcript. Chunks with no speech add nothing to it.
    """
    texts = []
    for i, chunk_path in enumerate(chunks, start=1):
        print(f"Transcribing chunk {i}/{len(chunks)}...")
        texts.append(transcribe_chunk(chunk_path, translate=translate))

    print("Transcription completed!")
    return " ".join(text for text in texts if text)
