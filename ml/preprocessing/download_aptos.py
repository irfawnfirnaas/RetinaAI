"""
Secure APTOS 2019 dataset downloader and validator using official `kagglehub`.

Authentication strictly uses `KAGGLE_API_TOKEN` (or secure hidden `getpass` input),
Colab Secrets (when in Google Colab), or existing Kaggle environment credentials.
Tokens are never printed, logged, or persisted to disk.
"""

from __future__ import annotations

import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple
import zipfile

import kagglehub
from kagglehub.config import get_kaggle_credentials

from ml.preprocessing.image_preprocessing import inspect_classification_dataset

COMPETITION_SLUG = "aptos2019-blindness-detection"
DEFAULT_APTOS_DIR = Path(__file__).resolve().parents[1] / "datasets" / "aptos"


def _find_aptos_paths(root_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Locate train.csv and train_images directory within root_dir (or one nested folder)."""
    csv_path = root_dir / "train.csv"
    img_dir = root_dir / "train_images"
    if csv_path.is_file() and img_dir.is_dir():
        return csv_path, img_dir

    for found_csv in sorted(root_dir.rglob("train.csv")):
        candidate_img = found_csv.parent / "train_images"
        if candidate_img.is_dir():
            return found_csv, candidate_img
    return None, None


def _has_existing_valid_aptos(aptos_dir: Path) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Check if a complete valid APTOS copy already exists to avoid redundant downloads."""
    csv_path, img_dir = _find_aptos_paths(aptos_dir)
    if csv_path is None or img_dir is None:
        return False, None

    try:
        clean_df, report = inspect_classification_dataset(
            csv_path=csv_path,
            image_dir=img_dir,
            check_duplicates=True,
        )
        if (
            len(clean_df) > 0
            and report["missing_images_count"] == 0
            and report["corrupted_images_count"] == 0
        ):
            return True, report
    except Exception:
        return False, None
    return False, None


def ensure_kaggle_token(interactive: bool = True) -> None:
    """
    Ensure Kaggle credentials exist via KAGGLE_API_TOKEN (preferred) or Colab/existing config.
    Never logs or echoes the token value.
    """
    if get_kaggle_credentials() is not None:
        return

    if not interactive or not sys.stdin.isatty():
        raise RuntimeError(
            "Kaggle authentication is not configured. Set the KAGGLE_API_TOKEN "
            "environment variable (or run interactively to enter it securely) before "
            "downloading APTOS 2019."
        )

    token = getpass("Enter Kaggle API Token (KAGGLE_API_TOKEN, input hidden): ").strip()
    if not token:
        raise RuntimeError("No Kaggle API token was provided.")
    os.environ["KAGGLE_API_TOKEN"] = token


def verify_kaggle_authentication() -> str:
    """Verify Kaggle authentication via `kagglehub.whoami()` without exposing tokens."""
    try:
        info = kagglehub.whoami()
        if isinstance(info, dict):
            username = info.get("username") or info.get("userName") or "authenticated"
            return str(username)
        return "authenticated"
    except Exception as exc:
        raise RuntimeError(
            f"Kaggle authentication failed ({type(exc).__name__}). "
            "Verify your KAGGLE_API_TOKEN is valid and active."
        ) from exc


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive safely into dest_dir while blocking zip-slip traversal."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_resolved / member.filename).resolve()
            member_path.relative_to(dest_resolved)
        zf.extractall(dest_resolved)


def _extract_archives_if_needed(target_dir: Path) -> None:
    """Extract top-level and nested competition zip archives if train.csv/train_images are packed."""
    csv_path, img_dir = _find_aptos_paths(target_dir)
    if csv_path is not None and img_dir is not None:
        return

    for archive in sorted(target_dir.glob("*.zip")):
        _safe_extract_zip(archive, target_dir)

    # Handle nested archives like train_images.zip if present
    for nested in sorted(target_dir.rglob("*.zip")):
        if nested.stem == "train_images" and not (nested.parent / "train_images").is_dir():
            _safe_extract_zip(nested, nested.parent / "train_images")
        elif nested.parent != target_dir:
            _safe_extract_zip(nested, nested.parent)


def download_and_validate_aptos(
    output_dir: Path = DEFAULT_APTOS_DIR,
    *,
    interactive: bool = True,
    force_download: bool = False,
) -> Dict[str, Any]:
    """
    Download APTOS 2019 via `kagglehub.competition_download` into `output_dir`
    (unless a valid copy already exists), then validate CSV, images, labels, and readability.
    """
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    if not force_download:
        already_valid, existing_report = _has_existing_valid_aptos(target_dir)
        if already_valid and existing_report is not None:
            return {
                "status": "already_exists_valid",
                "download_path": str(target_dir),
                "dataset_stats": existing_report,
            }

    ensure_kaggle_token(interactive=interactive)
    kaggle_user = verify_kaggle_authentication()

    try:
        downloaded_path = kagglehub.competition_download(
            COMPETITION_SLUG,
            output_dir=str(target_dir),
            force_download=force_download,
        )
    except Exception as exc:
        msg = str(exc)
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code == 403 or "403" in msg or "rules" in msg.lower():
            raise PermissionError(
                f"Access denied (403) for '{COMPETITION_SLUG}'. Accept the official "
                "competition rules at https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules "
                "while signed into your Kaggle account, then retry."
            ) from exc
        raise RuntimeError(
            f"APTOS download failed ({type(exc).__name__}). Ensure network access and valid Kaggle permissions."
        ) from exc

    resolved_download = Path(downloaded_path).resolve()
    _extract_archives_if_needed(resolved_download)
    if resolved_download != target_dir:
        _extract_archives_if_needed(target_dir)

    csv_path, img_dir = _find_aptos_paths(resolved_download)
    if csv_path is None or img_dir is None:
        csv_path, img_dir = _find_aptos_paths(target_dir)
    if csv_path is None or img_dir is None:
        raise FileNotFoundError(
            f"Downloaded APTOS archive under '{resolved_download}' is missing 'train.csv' or 'train_images/'."
        )

    clean_df, report = inspect_classification_dataset(
        csv_path=csv_path,
        image_dir=img_dir,
        check_duplicates=True,
    )
    if clean_df.empty:
        raise RuntimeError("Downloaded APTOS dataset contained 0 valid readable images.")

    # Cache clean dataframe & audit report inside dataset dir to avoid duplicate scans
    clean_df.to_csv(csv_path.parent / ".retinaai_clean_df.csv", index=False)
    (csv_path.parent / ".retinaai_inspection.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    return {
        "status": "downloaded_and_validated",
        "kaggle_user": kaggle_user,
        "download_path": str(csv_path.parent),
        "dataset_stats": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Securely download and validate APTOS 2019 via kagglehub."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_APTOS_DIR,
        help="Target directory for APTOS dataset (default: ml/datasets/aptos).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if a valid local copy exists.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Fail immediately instead of prompting for hidden token input.",
    )
    args = parser.parse_args()

    result = download_and_validate_aptos(
        output_dir=args.output_dir,
        interactive=not args.non_interactive,
        force_download=args.force,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
