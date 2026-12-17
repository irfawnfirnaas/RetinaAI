from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.preprocessing import download_aptos


def _create_valid_aptos_dir(target_dir: Path) -> None:
    img_dir = target_dir / "train_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    rows = []
    for grade in range(5):
        img_id = f"aptos_g{grade}"
        arr = rng.integers(30, 210, size=(256, 256, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_dir / f"{img_id}.png")
        rows.append({"id_code": img_id, "diagnosis": grade})
    pd.DataFrame(rows).to_csv(target_dir / "train.csv", index=False)


def test_skips_download_when_valid_aptos_already_exists(tmp_path, monkeypatch):
    aptos_dir = tmp_path / "aptos"
    _create_valid_aptos_dir(aptos_dir)

    called = {"count": 0}

    def fail_if_called(*_args, **_kwargs):
        called["count"] += 1
        raise AssertionError("kagglehub.competition_download should not be called")

    monkeypatch.setattr(download_aptos.kagglehub, "competition_download", fail_if_called)

    result = download_aptos.download_and_validate_aptos(aptos_dir, interactive=False)
    assert result["status"] == "already_exists_valid"
    assert result["dataset_stats"]["valid_images"] == 5
    assert called["count"] == 0


def test_raises_clear_error_when_kaggle_token_missing_non_interactive(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setattr(download_aptos, "get_kaggle_credentials", lambda: None)

    with pytest.raises(RuntimeError, match="KAGGLE_API_TOKEN"):
        download_aptos.download_and_validate_aptos(tmp_path / "aptos", interactive=False)


def test_downloads_extracts_and_validates_aptos_without_exposing_token(
    tmp_path, monkeypatch
):
    secret_token = "SUPER_SECRET_TOKEN_VALUE_12345"
    monkeypatch.setenv("KAGGLE_API_TOKEN", secret_token)
    monkeypatch.setattr(download_aptos, "verify_kaggle_authentication", lambda: "researcher")

    target_dir = tmp_path / "aptos"

    def fake_competition_download(handle: str, output_dir: str, force_download: bool = False):
        assert handle == "aptos2019-blindness-detection"
        out = Path(output_dir)
        staging = tmp_path / "staging"
        _create_valid_aptos_dir(staging)
        zip_path = out / "aptos2019-blindness-detection.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for item in staging.rglob("*"):
                if item.is_file():
                    zf.write(item, arcname=item.relative_to(staging))
        return str(out)

    monkeypatch.setattr(
        download_aptos.kagglehub, "competition_download", fake_competition_download
    )

    result = download_aptos.download_and_validate_aptos(target_dir, interactive=False)
    assert result["status"] == "downloaded_and_validated"
    assert result["kaggle_user"] == "researcher"
    assert result["dataset_stats"]["valid_images"] == 5
    assert secret_token not in str(result)


def test_handles_nested_train_images_zip_and_rules_403(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "DUMMY_TOKEN")
    monkeypatch.setattr(download_aptos, "verify_kaggle_authentication", lambda: "researcher")

    # 1. Nested train_images.zip extraction
    target_dir = tmp_path / "aptos_nested"

    def fake_nested_download(handle: str, output_dir: str, force_download: bool = False):
        out = Path(output_dir)
        staging = tmp_path / "staging_nested"
        _create_valid_aptos_dir(staging)
        (out / "train.csv").write_bytes((staging / "train.csv").read_bytes())
        nested_zip = out / "train_images.zip"
        with zipfile.ZipFile(nested_zip, "w") as zf:
            for img in (staging / "train_images").glob("*.png"):
                zf.write(img, arcname=img.name)
        return str(out)

    monkeypatch.setattr(
        download_aptos.kagglehub, "competition_download", fake_nested_download
    )
    res = download_aptos.download_and_validate_aptos(target_dir, interactive=False)
    assert res["status"] == "downloaded_and_validated"
    assert res["dataset_stats"]["valid_images"] == 5

    # 2. 403 competition rules error
    def fake_403(*_args, **_kwargs):
        raise RuntimeError("403 Forbidden - accept competition rules")

    monkeypatch.setattr(download_aptos.kagglehub, "competition_download", fake_403)
    with pytest.raises(PermissionError, match="competition rules"):
        download_aptos.download_and_validate_aptos(
            tmp_path / "aptos_403", interactive=False
        )
