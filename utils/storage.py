import json
import os
import re
import uuid
from datetime import datetime

MEETINGS_DIR = os.path.join("data", "meetings")


def _path(meeting_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{12}", meeting_id):
        raise ValueError(f"Invalid meeting id: {meeting_id}")
    return os.path.join(MEETINGS_DIR, f"{meeting_id}.json")


def new_meeting(source: str, transcript: str) -> dict:
    """Create a meeting record. The insights stay empty until analysis."""
    return {
        "id": uuid.uuid4().hex[:12],
        "title": source,
        "source": source,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "transcript": transcript,
        "summary": "",
        "action_items": "",
        "decisions": "",
        "questions": "",
    }


def save_meeting(meeting: dict) -> None:
    os.makedirs(MEETINGS_DIR, exist_ok=True)
    path = _path(meeting["id"])
    # Write to a side file first, so a crash cannot leave a half-written meeting
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(meeting, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def load_meeting(meeting_id: str) -> dict:
    """Load one meeting.

    Raises:
        ValueError: If the id is malformed or the file is damaged.
        FileNotFoundError: If there is no such meeting.
    """
    with open(_path(meeting_id), encoding="utf-8") as f:
        return json.load(f)


def list_meetings() -> list:
    """Return all saved meetings, newest first. Damaged files are skipped."""
    if not os.path.isdir(MEETINGS_DIR):
        return []

    meetings = []
    for name in os.listdir(MEETINGS_DIR):
        if name.endswith(".json"):
            try:
                meetings.append(load_meeting(name[: -len(".json")]))
            except (ValueError, OSError):
                print(f"Skipping unreadable meeting file: {name}")
    return sorted(meetings, key=lambda m: m["created_at"], reverse=True)


def delete_meeting(meeting_id: str) -> None:
    os.remove(_path(meeting_id))
