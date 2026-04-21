from __future__ import annotations

import subprocess
from pathlib import Path
from pathlib import PurePosixPath
from urllib.parse import quote, unquote, urlparse


ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
POSTER_DIR = STATIC_DIR / "posters"
PLACEHOLDER_POSTER_URL = "/static/posters/placeholder.svg"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


def ensure_dirs() -> None:
    POSTER_DIR.mkdir(parents=True, exist_ok=True)


def _poster_path(movie_uid: str, extension: str) -> Path:
    safe_ext = extension.lower().lstrip(".") or "jpg"
    if safe_ext not in {"jpg", "jpeg", "png", "webp", "gif"}:
        safe_ext = "jpg"
    return POSTER_DIR / f"{movie_uid}.{safe_ext}"


def _is_valid_image_file(path: Path) -> bool:
    try:
        header = path.read_bytes()[:12]
    except OSError:
        return False

    if header.startswith(b"\xff\xd8\xff"):
        return True
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if header.startswith(b"GIF87a") or header.startswith(b"GIF89a"):
        return True
    if len(header) >= 12 and header[0:4] == b"RIFF" and header[8:12] == b"WEBP":
        return True
    return False


def find_local_poster(movie_uid: str) -> Path | None:
    path_glob = f"{movie_uid}.*"
    for candidate in POSTER_DIR.glob(path_glob):
        if candidate.is_file() and candidate.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
            return candidate
    return None


def poster_url_from_local(movie_uid: str) -> str | None:
    local = find_local_poster(movie_uid)
    if not local:
        return None
    return f"/static/posters/{local.name}"


def _extension_from_url(source_url: str) -> str:
    suffix = Path(urlparse(source_url).path).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
        return suffix.lstrip(".")
    return "jpg"


def _canonical_source_url(source_url: str) -> str:
    text = str(source_url or "").strip()
    if not text:
        return ""
    if "Special:FilePath/" in text:
        return text

    path = PurePosixPath(urlparse(text).path)
    filename = ""
    parts = path.parts
    if "thumb" in parts and len(parts) >= 2:
        filename = parts[-2]
    elif parts:
        filename = parts[-1]

    if not filename:
        return text

    return f"https://en.wikipedia.org/wiki/Special:FilePath/{quote(unquote(filename))}"


def download_poster(movie_uid: str, source_url: str, retries: int = 3) -> Path | None:
    ensure_dirs()
    source_url = _canonical_source_url(str(source_url or "").strip())
    if not source_url:
        return None

    existing = find_local_poster(movie_uid)
    if existing:
        return existing

    extension = _extension_from_url(source_url)
    target = _poster_path(movie_uid, extension)
    temp_target = target.with_suffix(target.suffix + ".part")

    if target.exists() and target.stat().st_size > 0:
        return target

    command = [
        "curl.exe",
        "-L",
        "--silent",
        "--show-error",
        "--fail",
        "--connect-timeout",
        "10",
        "--max-time",
        "25",
        "-A",
        USER_AGENT,
        "-o",
        str(temp_target),
        source_url,
    ]

    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True)
    except FileNotFoundError:
        return None

    if result.returncode != 0:
        if temp_target.exists():
            temp_target.unlink(missing_ok=True)
        return None

    if not temp_target.exists() or temp_target.stat().st_size == 0:
        temp_target.unlink(missing_ok=True)
        return None

    temp_target.replace(target)
    return target


def resolve_poster_url(movie_uid: str, source_url: str | None) -> str:
    # 1. Check if we already have it locally
    local_url = poster_url_from_local(movie_uid)
    if local_url:
        return local_url

    # 2. If not, return the source URL directly if it's external (TMDB, etc.)
    # This avoids blocking for seconds during API requests.
    if source_url:
        clean_url = str(source_url).strip()
        if clean_url.startswith("http"):
            return clean_url

    return PLACEHOLDER_POSTER_URL
