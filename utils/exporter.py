import re
from datetime import datetime
from pathlib import Path

from fpdf import FPDF

# Mukta covers both Latin and Devanagari, so Hindi transcripts export correctly
FONT_DIR = Path(__file__).resolve().parent.parent / "static" / "fonts"

SECTIONS = [
    ("Summary", "summary"),
    ("Action items", "action_items"),
    ("Decisions", "decisions"),
    ("Open questions", "questions"),
    ("Transcript", "transcript"),
]


def _plain(text: str) -> str:
    """Remove the Markdown marks the LLM adds, which would print literally."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    return re.sub(r"^(\s*)[*-]\s+", r"\1• ", text, flags=re.MULTILINE)


def _details(meeting: dict) -> str:
    created = datetime.fromisoformat(meeting["created_at"])
    return f"{created:%d %B %Y, %H:%M}  |  {meeting['source']}"


def file_name(meeting: dict, extension: str) -> str:
    # Only drop unsafe characters: \w would strip Hindi vowel signs
    slug = re.sub(r"[\s\x00-\x1f<>:\"/\\|?*.,]+", "-", meeting["title"])
    slug = slug.strip("-").lower()[:60]
    return f"{slug or 'meeting'}.{extension}"


def to_txt(meeting: dict) -> str:
    parts = [meeting["title"], _details(meeting)]
    for heading, key in SECTIONS:
        if meeting[key]:
            parts.append(f"{heading.upper()}\n{_plain(meeting[key])}")
    return "\n\n".join(parts) + "\n"


def to_pdf(meeting: dict) -> bytes:
    pdf = FPDF()
    pdf.set_margin(20)
    pdf.set_auto_page_break(True, margin=20)
    pdf.add_font("Mukta", "", FONT_DIR / "Mukta-Regular.ttf")
    pdf.add_font("Mukta", "B", FONT_DIR / "Mukta-Bold.ttf")
    pdf.set_text_shaping(True)
    pdf.set_title(meeting["title"])
    pdf.add_page()

    def write(text, size, style="", color=(19, 32, 28), gap=0):
        pdf.set_font("Mukta", style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(
            0, size * 0.55, text, align="L", new_x="LMARGIN", new_y="NEXT"
        )
        pdf.ln(gap)

    write(meeting["title"], 22, "B", gap=1)
    write(_details(meeting), 10, color=(86, 99, 94), gap=7)
    for heading, key in SECTIONS:
        if meeting[key]:
            write(heading, 14, "B", color=(11, 107, 79), gap=1)
            write(_plain(meeting[key]), 11, gap=6)

    return bytes(pdf.output())
