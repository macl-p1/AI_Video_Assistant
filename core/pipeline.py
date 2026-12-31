import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import build_rag_chain, load_rag_chain
from core.summarize import generate_title, summarize
from core.transcriber import transcribe_all
from core.vector_store import delete_vector_store
from utils.audio_processor import is_link, process_input
from utils.storage import delete_meeting, new_meeting, save_meeting

# Whisper needs a lot of memory, so only one recording is transcribed at a time
_transcribe_lock = threading.Lock()


def _collection_name(meeting: dict) -> str:
    return f"meeting_{meeting['id']}"


def _delete_audio(chunks: list, downloaded: bool) -> None:
    """Delete the files process_input made, but never the user's own file."""
    converted = chunks[0].rsplit("_chunk_", 1)[0]
    leftovers = [*chunks, converted]

    if downloaded:
        leftovers.append(converted.removesuffix("_converted.wav") + ".wav")

    for path in leftovers:
        if os.path.exists(path):
            os.remove(path)


def transcribe_source(
    source: str, name: str = "", translate: bool = False, on_progress=None
) -> dict:
    """Turn a video link or media file into a saved meeting with a transcript.

    Args:
        source: Video link, or path of a local audio/video file.
        name: Shown as the meeting's source. Defaults to source.
        translate: If True, translate the speech into English.
        on_progress: Optional function called as on_progress(stage, fraction),
            where stage is "audio" or "transcribe" and fraction is 0 to 1.

    Returns:
        The saved meeting. Its insights are empty until analyze_meeting runs.

    Raises:
        ValueError: If the recording contains no speech.
    """
    report = on_progress or (lambda stage, fraction: None)

    report("audio", 0)
    chunks = process_input(source)

    try:
        report("transcribe", 0)
        with _transcribe_lock:
            transcript = transcribe_all(
                chunks,
                translate=translate,
                on_progress=lambda fraction: report("transcribe", fraction),
            )
    finally:
        _delete_audio(chunks, downloaded=is_link(source))

    if not transcript:
        raise ValueError("No speech was found in this recording")

    # Saved now so that a failed API call cannot lose a long transcription
    meeting = new_meeting(name or source, transcript)
    save_meeting(meeting)
    return meeting


def analyze_meeting(meeting: dict, on_progress=None) -> dict:
    """Fill in the title, summary and other insights, then save the meeting.

    Args:
        meeting: A meeting with a transcript.
        on_progress: Optional function called as on_progress("analyze",
            fraction) as each insight is finished.
    """
    report = on_progress or (lambda stage, fraction: None)
    tasks = {
        "title": generate_title,
        "summary": summarize,
        "action_items": extract_action_items,
        "decisions": extract_key_decisions,
        "questions": extract_questions,
    }
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = {
            key: pool.submit(task, meeting["transcript"])
            for key, task in tasks.items()
        }
        for done, _ in enumerate(as_completed(futures.values()), start=1):
            report("analyze", done / len(tasks))
        insights = {key: future.result().strip() for key, future in futures.items()}

    meeting = {**meeting, **insights}
    save_meeting(meeting)
    return meeting


def get_chat_chain(meeting: dict):
    """Return the question-answering chain, indexing the transcript if needed."""
    name = _collection_name(meeting)
    try:
        return load_rag_chain(name)
    except ValueError:
        return build_rag_chain(meeting["transcript"], name)


def remove_meeting(meeting: dict) -> None:
    """Delete a meeting and its search index."""
    delete_vector_store(_collection_name(meeting))
    delete_meeting(meeting["id"])
