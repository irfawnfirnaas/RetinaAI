import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, status

SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
SAFE_ASSET_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def generate_screening_id() -> str:
    """Generate a unique, URL-safe screening identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    token = secrets.token_hex(4).upper()
    return f"SCR-{stamp}-{token}"


def validate_screening_id(screening_id: str) -> str:
    if not SAFE_ID_PATTERN.match(screening_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid screening identifier format.",
        )
    return screening_id


def generate_safe_filename(extension: str) -> str:
    clean_ext = extension.lower().lstrip(".")
    if clean_ext not in {"jpg", "jpeg", "png"}:
        clean_ext = "png"
    return f"{secrets.token_hex(16)}.{clean_ext}"


def safe_resolve_storage_path(base_dir: Path, *parts: str) -> Path:
    """Resolve a path inside base_dir while blocking path traversal attempts."""
    resolved_base = base_dir.resolve()
    for part in parts:
        if not part or ".." in part or "/" in part or "\\" in part:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid storage asset path.",
            )
    candidate = (resolved_base / Path(*parts)).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path traversal attempt rejected.",
        ) from exc
    return candidate
