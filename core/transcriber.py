import os

from faster_whisper import BatchedInferencePipeline, WhisperModel

# Whisper model size: tiny, base, small, medium, large or turbo
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

# Speech is cut at pauses and this many pieces are transcribed at the same time.
# Higher values need more memory.
BATCH_SIZE = 4
# Leave some of the CPU free for the app and the rest of the computer
CPU_THREADS = int(
    os.getenv("WHISPER_THREADS") or max(4, (os.cpu_count() or 4) * 2 // 3)
)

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


def transcribe_chunk(chunk_path: str, translate: bool = False, on_progress=None) -> str:
    """Transcribe a single audio file.

    Args:
        chunk_path: Path of the audio file.
        translate: If True, translate the speech into English instead of
            transcribing it in the spoken language.
        on_progress: Optional function called with the fraction done, 0 to 1,
            as the pieces of the file are finished.

    Returns:
        The transcript text, without surrounding spaces.
    """
    model = load_model()
    task = "translate" if translate else "transcribe"
    # vad_filter skips silence, where Whisper tends to invent words
    segments, info = model.transcribe(
        chunk_path, task=task, vad_filter=True, batch_size=BATCH_SIZE
    )
    texts = []
    for segment in segments:  # each piece is transcribed as the loop reaches it
        texts.append(segment.text)
        if on_progress:
            on_progress(min(segment.end / info.duration, 1))
    return "".join(texts).strip()


def transcribe_all(chunks: list, translate: bool = False, on_progress=None) -> str:
    """Transcribe audio chunks in order and join them into one transcript.

    Args:
        chunks: Audio file paths, in playback order.
        translate: If True, translate the speech into English.
        on_progress: Optional function called with the fraction of all chunks
            done, 0 to 1.

    Returns:
        The full transcript. Chunks with no speech add nothing to it.
    """
    report = on_progress or (lambda fraction: None)
    texts = []
    report(0)
    for i, chunk_path in enumerate(chunks, start=1):
        print(f"Transcribing chunk {i}/{len(chunks)}...")
        texts.append(
            transcribe_chunk(
                chunk_path,
                translate=translate,
                on_progress=lambda part, i=i: report((i - 1 + part) / len(chunks)),
            )
        )
        report(i / len(chunks))

    print("Transcription completed!")
    return " ".join(text for text in texts if text)
