import os
from datetime import datetime
from pathlib import Path

import streamlit as st

from core.llm import DAILY_TOKEN_LIMIT, tokens_used_today
from core.pipeline import analyze_meeting, get_chat_chain, remove_meeting
from ui.jobs import Job, explain
from utils import exporter, storage

CSS = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
MEDIA_TYPES = [
    "mp4", "mov", "mkv", "webm", "avi", "mp3", "m4a", "wav", "ogg", "flac", "aac",
]  # fmt: skip
STAGES = [
    ("audio", "Getting the audio"),
    ("transcribe", "Transcribing the speech"),
    ("analyze", "Writing the minutes"),
]
STARTERS = ["What was decided?", "Who has to do what?", "What is still open?"]

EXAMPLE = """
<figure class="example" aria-label="Example of a transcript turned into minutes">
  <figcaption>Example</figcaption>
  <p class="said">
    The checkout page is finished, but payment testing is still open.
    <mark>I will finish payment testing by Thursday.</mark> Great. Then
    <mark>we have decided to launch on Monday</mark>, not Friday. One more thing.
    <mark>Do we support refunds on day one?</mark> Nobody knows yet.
  </p>
  <dl class="noted">
    <div><dt>Action</dt><dd>Finish payment testing. Priya, Thursday</dd></div>
    <div><dt>Decision</dt><dd>Launch on Monday</dd></div>
    <div><dt>Open question</dt><dd>Are refunds supported on day one?</dd></div>
  </dl>
</figure>
"""


def plain(text: str) -> str:
    """Stop Streamlit from reading amounts like $5 as maths."""
    return text.replace("$", "\\$")


def open_meeting(meeting_id: str = "") -> None:
    st.query_params.clear()
    if meeting_id:
        st.query_params["meeting"] = meeting_id


def render() -> None:
    st.html(f"<style>{CSS}</style>")
    meeting_id = st.query_params.get("meeting", "")
    sidebar(meeting_id)

    if meeting_id:
        try:
            meeting = storage.load_meeting(meeting_id)
        except (ValueError, OSError):
            st.error("This meeting does not exist. It may have been deleted.")
            return
        meeting_page(meeting)
    elif "job" in st.session_state:
        progress_page()
    else:
        home_page()


def sidebar(current_id: str) -> None:
    with st.sidebar:
        st.markdown("**AI Video Assistant**")
        running = "job" in st.session_state
        st.button(
            "View progress" if running else "New meeting",
            icon=":material/hourglass_top:" if running else ":material/add:",
            type="primary",
            width="stretch",
            on_click=open_meeting,
        )
        st.caption(
            f"OpenAI tokens today: {tokens_used_today():,} of {DAILY_TOKEN_LIMIT:,}"
        )
        meetings = storage.list_meetings()
        if not meetings:
            st.caption("Finished meetings are listed here.")
            return
        st.caption("Meetings")
        with st.container(key="library", gap="xsmall"):
            for meeting in meetings:
                st.button(
                    plain(meeting["title"]),
                    key=f"open_{meeting['id']}",
                    type="secondary" if meeting["id"] == current_id else "tertiary",
                    width="stretch",
                    on_click=open_meeting,
                    args=(meeting["id"],),
                )


def home_page() -> None:
    form, example = st.columns([1.1, 1], gap="large")
    with example:
        st.html(EXAMPLE)
    with form:
        st.title("Turn a recording into meeting minutes", anchor=False)
        st.markdown(
            "Add a video or audio recording. You get a summary, action items, "
            "decisions and open questions, and you can ask about anything said."
        )
        if not os.getenv("OPENAI_API_KEY"):
            st.warning(
                "No OpenAI API key found. Add OPENAI_API_KEY to the .env file and "
                "restart the app."
            )
        if error := st.session_state.pop("job_error", ""):
            st.error(plain(error))
        source_form()


def source_form() -> None:
    kind = st.segmented_control(
        "Recording",
        ["Video link", "Upload a file"],
        default="Video link",
        required=True,
        label_visibility="collapsed",
    )
    link, upload = "", None
    if kind == "Video link":
        link = st.text_input(
            "Video link", placeholder="https://www.youtube.com/watch?v=..."
        ).strip()
    else:
        upload = st.file_uploader("Video or audio file", type=MEDIA_TYPES)

    translate = st.checkbox("Translate the speech into English")
    if st.button("Create minutes", type="primary"):
        if kind == "Video link" and not link.lower().startswith(
            ("http://", "https://")
        ):
            st.error("Paste a full link, starting with https://")
        elif kind != "Video link" and upload is None:
            st.error("Choose a file first.")
        else:
            name = upload.name if upload else link
            st.session_state.job = Job(name, translate, link, upload)
            st.rerun()
    st.caption(
        "The app transcribes the speech itself. Only the text is sent to OpenAI, to "
        "write the minutes and answer questions."
    )


def progress_page() -> None:
    st.title("Working on your recording", anchor=False)
    st.caption(plain(st.session_state.job.name))
    progress_steps()


@st.fragment(run_every=1)
def progress_steps() -> None:
    job = st.session_state.get("job")
    if job is None:
        return
    if job.done:
        del st.session_state.job
        if job.error:
            st.session_state.job_error = job.error
        # With a transcript saved, the meeting page can offer to try again
        if job.meeting_id:
            open_meeting(job.meeting_id)
        st.rerun()

    current = [key for key, _ in STAGES].index(job.stage)
    # Getting the audio is short and has no measurable progress
    now = "In progress" if job.stage == "audio" else f"{job.fraction:.0%}"
    items = ""
    for i, (_, label) in enumerate(STAGES):
        state = "done" if i < current else "now" if i == current else "next"
        note = {"done": "Done", "now": now, "next": ""}[state]
        items += f'<li class="{state}"><span>{label}</span><em>{note}</em></li>'
    st.html(f'<ol class="steps">{items}</ol>')
    if job.stage != "audio":
        with st.container(key="progress_bar"):
            st.progress(job.fraction)
    st.caption(
        "Long recordings can take a while to transcribe. You can open other "
        "meetings in the meantime."
    )


def meeting_page(meeting: dict) -> None:
    created = datetime.fromisoformat(meeting["created_at"])
    st.title(plain(meeting["title"]), anchor=False)
    st.caption(plain(f"{created:%d %B %Y, %H:%M} · {meeting['source']}"))

    notes, chat = st.columns([1.5, 1], gap="large")
    with notes:
        if meeting["summary"]:
            meeting_notes(meeting)
        else:
            missing_notes(meeting)
        meeting_actions(meeting)
    with chat, st.container(key="chat", border=True):
        chat_panel(meeting)


def missing_notes(meeting: dict) -> None:
    error = st.session_state.pop("job_error", "")
    st.warning(
        plain(f"The transcript is saved, but the minutes are not written yet. {error}")
    )
    if st.button("Write the minutes", type="primary"):
        try:
            with st.spinner("Writing the minutes..."):
                analyze_meeting(meeting)
        except Exception as e:
            st.session_state.job_error = explain(e)
        st.rerun()
    st.markdown(plain(meeting["transcript"]))


def meeting_notes(meeting: dict) -> None:
    tabs = st.tabs([heading for heading, _ in exporter.SECTIONS])
    for tab, (_, key) in zip(tabs, exporter.SECTIONS):
        with tab, st.container(key=f"notes_{key}"):
            st.markdown(plain(meeting[key]))


def meeting_actions(meeting: dict) -> None:
    with st.container(horizontal=True, key="meeting_actions"):
        st.download_button(
            "Download PDF",
            data=lambda: exporter.to_pdf(meeting),
            file_name=exporter.file_name(meeting, "pdf"),
            mime="application/pdf",
            icon=":material/download:",
            on_click="ignore",
        )
        st.download_button(
            "Download text",
            data=lambda: exporter.to_txt(meeting),
            file_name=exporter.file_name(meeting, "txt"),
            icon=":material/download:",
            on_click="ignore",
        )
        if st.button("Delete", type="tertiary", icon=":material/delete:"):
            confirm_delete(meeting)


@st.dialog("Delete this meeting?")
def confirm_delete(meeting: dict) -> None:
    st.markdown(
        plain(f"The minutes and transcript of **{meeting['title']}** will be deleted.")
    )
    st.caption("This cannot be undone. The original recording is not affected.")
    if st.button("Delete meeting", type="primary"):
        remove_meeting(meeting)
        open_meeting()
        st.rerun()


@st.cache_resource(max_entries=20, show_spinner=False)
def chat_chain(meeting_id: str, _meeting: dict):
    return get_chat_chain(_meeting)


@st.fragment
def chat_panel(meeting: dict) -> None:
    st.subheader("Ask about this meeting", anchor=False)
    messages = st.session_state.setdefault(f"chat_{meeting['id']}", [])
    history = st.container(height=400, border=False, key="chat_history")
    question = st.chat_input("Ask a question", key=f"ask_{meeting['id']}")

    with history:
        if not messages and not question:
            starters = st.empty()
            with starters.container():
                st.caption(
                    "Answers come only from the transcript. Each question is "
                    "answered on its own, so name what you mean."
                )
                for starter in STARTERS:
                    if st.button(starter, key=f"starter_{starter}"):
                        question = starter
            if question:
                starters.empty()

        for message in messages:
            st.chat_message(message["role"]).markdown(plain(message["text"]))

        if question:
            st.chat_message("user").markdown(plain(question))
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Searching the transcript..."):
                        chain = chat_chain(meeting["id"], meeting)
                        stream = chain.stream(question)
                        first = next(stream, "")

                    def answer_parts():
                        yield plain(first)
                        for part in stream:
                            yield plain(part)

                    answer = st.write_stream(answer_parts()).replace("\\$", "$")
                except Exception as e:
                    st.error(plain(explain(e)))
                    return
            messages += [
                {"role": "user", "text": question},
                {"role": "assistant", "text": answer},
            ]
