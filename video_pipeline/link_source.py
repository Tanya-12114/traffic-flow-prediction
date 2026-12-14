"""
link_source.py
--------------
Source-agnostic helpers for turning a pasted video link into something the
pipeline can use.

The UI treats every link as a generic "video link" — it never needs to know
(or show) which site it came from. This module keeps that promise:

  * is_valid_link()   — cheap http(s) URL check for instant feedback
  * resolve_stream()  — find the direct media URL WITHOUT downloading, so the
                        Live Monitor can open it with OpenCV immediately
  * fetch_video()     — download to data/videos (used by the Analyze tab)
  * friendly_error()  — turn extractor errors into short, brand-free messages

Works with anything yt-dlp supports plus plain direct links (.mp4, .m3u8 ...).
"""

import re
from pathlib import Path
from urllib.parse import urlparse

from video_pipeline.yt_downloader import download_video, install_ytdlp

_DIRECT_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m3u8", ".mpd", ".ts")


def is_valid_link(url: str) -> bool:
    """True for a well-formed http(s) URL."""
    try:
        p = urlparse((url or "").strip())
    except Exception:
        return False
    return p.scheme in ("http", "https") and bool(p.netloc) and "." in p.netloc


def is_direct_media(url: str) -> bool:
    """True if the link already points at a media file / playlist."""
    return urlparse(url).path.lower().endswith(_DIRECT_EXT)


def friendly_error(err: Exception) -> str:
    """Short, user-facing message. Never leaks the name of the source site."""
    raw = str(err)
    low = raw.lower()
    if "private" in low or "sign in" in low or "login" in low or "members" in low:
        return "This video is private or needs a sign-in. Try a public link."
    if "unavailable" in low or "removed" in low or "not available" in low or "404" in low:
        return "This video is unavailable. Check the link and try again."
    if "age" in low and "restrict" in low:
        return "This video is age-restricted and can't be opened."
    if "unsupported url" in low:
        return "This link isn't a supported video page."
    if "geo" in low or "country" in low:
        return "This video isn't available in your region."
    if any(k in low for k in ("urlopen", "network", "timed out", "connection",
                              "resolve", "unreachable", "ssl")):
        return "Couldn't reach that link. Check your connection and try again."
    # Fallback: strip ANSI codes + any brand / tool names, keep it short.
    msg = re.sub(r"\x1b\[[0-9;]*m", "", raw)
    msg = re.sub(r"(?i)\[?(you ?tube|yt-?dlp|youtu\.be)(:\w+)?\]?:?", "", msg)
    msg = re.sub(r"(?i)error:\s*", "", msg).strip()
    msg = re.sub(r"\s+", " ", msg)
    return (msg[:160] + "…") if len(msg) > 160 else (msg or "Could not open that link.")


def resolve_stream(url: str, max_height: int = 480) -> dict:
    """
    Resolve a link to a direct media URL without downloading anything.

    Returns {"url", "title", "is_live", "duration"}. Direct media links are
    passed straight through. Raises RuntimeError (with a friendly message)
    on failure.
    """
    url = url.strip()
    if not is_valid_link(url):
        raise RuntimeError("That doesn't look like a valid link.")
    if is_direct_media(url):
        return {"url": url, "title": Path(urlparse(url).path).name,
                "is_live": url.lower().endswith(".m3u8"), "duration": None}

    install_ytdlp()
    import yt_dlp

    fmt = (f"best[height<={max_height}][ext=mp4]/best[height<={max_height}]"
           f"/best[ext=mp4]/best")
    last_err = None
    # Default clients first, then a mobile-client fallback.
    for extractor_args in (None, {"youtube": {"player_client": ["android"]}}):
        opts = {"format": fmt, "noplaylist": True, "quiet": True,
                "no_warnings": True, "skip_download": True,
                "socket_timeout": 15}
        if extractor_args:
            opts["extractor_args"] = extractor_args
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
            direct = info.get("url")
            if not direct and info.get("requested_formats"):
                direct = info["requested_formats"][0].get("url")
            if direct:
                return {"url": direct,
                        "title": (info.get("title") or "Video")[:80],
                        "is_live": bool(info.get("is_live")),
                        "duration": info.get("duration")}
        except Exception as e:          # try the next client
            last_err = e
    raise RuntimeError(friendly_error(last_err or RuntimeError("no stream found")))


def fetch_video(url: str, output_dir: str = "data/videos",
                filename: str = None, max_height: int = 480) -> str:
    """Download a link to disk and return the file path (friendly errors)."""
    url = url.strip()
    if not is_valid_link(url):
        raise RuntimeError("That doesn't look like a valid link.")
    try:
        return download_video(url, output_dir, filename, max_height)
    except Exception as e:
        raise RuntimeError(friendly_error(e)) from None
