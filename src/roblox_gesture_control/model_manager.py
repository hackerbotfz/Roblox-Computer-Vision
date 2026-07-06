"""Download and locate the MediaPipe hand-landmarker model."""

from __future__ import annotations

import logging
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


class ModelDownloadError(RuntimeError):
    pass


def ensure_model(model_path: Path, model_url: str) -> Path:
    """Return the local model path, downloading it once if it is missing."""
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Hand-landmarker model not found. Downloading (~8 MB) from %s", model_url)

    # Download to a temp file first so an interrupted download never leaves a
    # truncated .task in place that would fail to load on the next run.
    tmp_path = model_path.with_suffix(model_path.suffix + ".part")
    try:
        urllib.request.urlretrieve(model_url, tmp_path)
        tmp_path.replace(model_path)
    except (urllib.error.URLError, OSError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Could not download the model from {model_url}: {exc}\n"
            f"Download it manually and save it to {model_path}"
        ) from exc

    log.info("Model saved to %s", model_path)
    return model_path
