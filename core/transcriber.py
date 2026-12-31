import os

from faster_whisper import BatchedInferencePipeline, WhisperModel

# Whisper model size: tiny, base, small, medium, large or turbo
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

# Speech is cut at pauses and this many pieces are transcribed at the same time.
# Higher values need more memory.
BATCH_SIZE = 4
# Leave some of the CPU free for the app and the rest of the computer
CPU_THREADS = max(4, (os.cpu_count() or 4) * 2 // 3)

_model = None


def load_model() -> BatchedInferencePipeline:
    """Load the Whisper model on first use and reuse it afterwards.

    Returns:
        The model named by WHISPER_MODEL.
    """
    global _model

    if _model is None:
        print(f"Loading Whisper model '{WHISPER_MODEL}'...")
        # int8 needs far less memory than full precision, and is faster on a CPU
        _model = BatchedInferencePipeline(
            WhisperModel(
                WHISPER_MODEL,
                device="cpu",
                compute_type="int8",
                cpu_threads=CPU_THREADS,
            )
        )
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
    # vad_filter skips silence, where Whisper tends to invent words
    segments, _ = model.transcribe(
        chunk_path, task=task, vad_filter=True, batch_size=BATCH_SIZE
    )
    return "".join(segment.text for segment in segments).strip()


def transcribe_all(chunks: list, translate: bool = False, on_progress=None) -> str:
    """Transcribe audio chunks in order and join them into one transcript.

    Args:
        chunks: Audio file paths, in playback order.
        translate: If True, translate the speech into English.
        on_progress: Optional function called as on_progress(done, total)
            before the first chunk and after each one.

    Returns:
        The full transcript. Chunks with no speech add nothing to it.
    """
    texts = []
    if on_progress:
        on_progress(0, len(chunks))
    for i, chunk_path in enumerate(chunks, start=1):
        print(f"Transcribing chunk {i}/{len(chunks)}...")
        texts.append(transcribe_chunk(chunk_path, translate=translate))
        if on_progress:
            on_progress(i, len(chunks))

    print("Transcription completed!")
    return " ".join(text for text in texts if text)
