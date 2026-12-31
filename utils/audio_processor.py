import os

import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
# Chunks shorter than this are merged into the previous chunk
MIN_CHUNK_MS = 1000


def download_youtube_audio(url: str) -> str:
    """Download the audio track of a single online video as a WAV file.

    Args:
        url: Link to a YouTube video (or any video page yt-dlp supports).
            For a video opened from inside a playlist, only that video is
            downloaded.

    Returns:
        Path of the WAV file saved in DOWNLOAD_DIR.

    Raises:
        ValueError: If the link is a whole playlist or a live stream.
        yt_dlp.utils.DownloadError: If the video cannot be downloaded
            (invalid link, private video, no network, etc.).
    """
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    # The video ID keeps same-titled videos apart; .100B avoids "filename too long"
    output_path = os.path.join(DOWNLOAD_DIR, "%(title).100B [%(id)s].%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        "noplaylist": True,
        "extract_flat": "in_playlist",  # don't download every item of a playlist
        "match_filter": yt_dlp.utils.match_filter_func("!is_live"),
        "quiet": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    if info.get("_type") == "playlist":
        raise ValueError(
            f"Playlists are not supported, give a single video link: {url}"
        )

    # yt-dlp records the final path here, after the WAV conversion
    downloads = info.get("requested_downloads")
    if not downloads:
        raise ValueError(f"Nothing was downloaded (is it a live stream?): {url}")
    return downloads[0]["filepath"]


def convert_to_wav(input_path: str) -> str:
    """Convert an audio or video file to 16 kHz mono WAV using pydub.

    Args:
        input_path: Path of any audio/video file that FFmpeg can read.

    Returns:
        Path of the new file, saved next to the input as
        "<name>_converted.wav".

    Raises:
        FileNotFoundError: If input_path is not an existing file.
        ValueError: If the file has no audio track.
        pydub.exceptions.CouldntDecodeError: If the file is corrupt or is
            not a media file.
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"File not found: {input_path}")

    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    try:
        audio = AudioSegment.from_file(input_path)
    except IndexError:
        # pydub fails this way when a file has no audio stream
        raise ValueError(f"No audio track found in: {input_path}") from None
    audio = audio.set_channels(1).set_frame_rate(16000)  # 16 kHz
    audio.export(output_path, format="wav").close()
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: float = 10) -> list:
    """Split a WAV file into smaller files to feed to the Whisper model.

    A final piece shorter than one second is merged into the chunk before
    it, so that chunk can be slightly longer than chunk_minutes.

    Args:
        wav_path: Path of the WAV file to split.
        chunk_minutes: Length of each chunk in minutes. Must be positive.

    Returns:
        List of chunk file paths, in playback order.

    Raises:
        ValueError: If chunk_minutes is too small or the file has no audio.
        FileNotFoundError: If wav_path does not exist.
    """
    chunk_ms = int(chunk_minutes * 60 * 1000)
    if chunk_ms < MIN_CHUNK_MS:
        raise ValueError(
            f"chunk_minutes must be at least 1 second, got {chunk_minutes}"
        )

    audio = AudioSegment.from_wav(wav_path)
    if len(audio) == 0:
        raise ValueError(f"No audio found in: {wav_path}")

    starts = list(range(0, len(audio), chunk_ms))
    if len(starts) > 1 and len(audio) - starts[-1] < MIN_CHUNK_MS:
        starts.pop()

    chunks = []
    for i, start in enumerate(starts):
        # The last chunk runs to the end of the audio
        end = starts[i + 1] if i + 1 < len(starts) else len(audio)
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        audio[start:end].export(chunk_path, format="wav").close()
        chunks.append(chunk_path)

    return chunks


def is_link(source: str) -> bool:
    return source.strip().strip("\"'").lower().startswith(("http://", "https://"))


def process_input(source: str) -> list:
    """Turn a video link or a local media file into Whisper-ready chunks.

    Args:
        source: An http(s) link, or the path of a local audio/video file.
            Surrounding spaces and quotes are ignored, and "~" is expanded.

    Returns:
        List of 16 kHz mono WAV chunk paths, in playback order.

    Raises:
        ValueError: If source is empty, or the link or audio is unusable.
        FileNotFoundError: If the local file does not exist.
    """
    # Pasted or drag-and-dropped paths often arrive wrapped in quotes
    source = source.strip()
    if len(source) >= 2 and source[0] == source[-1] and source[0] in "\"'":
        source = source[1:-1].strip()
    if not source:
        raise ValueError("No video link or file path was given")

    if is_link(source):
        print("Detected URL. Downloading audio...")
        input_path = download_youtube_audio(source)
    else:
        print("Detected local file.")
        input_path = os.path.expanduser(source)

    # Downloads need this too: they are not 16 kHz mono yet
    print("Converting to 16 kHz mono WAV...")
    wav_path = convert_to_wav(input_path)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks
