"""Automated, resilient ingestion for the public Olist v2 ZIP archive."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from engine.constants import (
    OPTIONAL_CSV_FILES,
    RAW_DIR,
    RAW_MANIFEST_PATH,
    RAW_ZIP_PATH,
    REQUIRED_CSV_FILES,
    SOURCE_ATTRIBUTION,
    SOURCE_LICENSE,
    SOURCE_NAME,
    SOURCE_PAGE_URL,
    SOURCE_URL,
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
CHUNK_SIZE = 1024 * 256
MIN_EXPECTED_ZIP_BYTES = 10 * 1024 * 1024  # Olist v2 ZIP is ~44.7 MB


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_olist_zip(zip_path: Path) -> dict[str, Any]:
    """Verify ZIP integrity and presence of all required Olist CSV files."""
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")
    size_bytes = zip_path.stat().st_size
    if size_bytes < MIN_EXPECTED_ZIP_BYTES:
        raise ValueError(
            f"ZIP file is unexpectedly small ({size_bytes} bytes < {MIN_EXPECTED_ZIP_BYTES} bytes)"
        )
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"File is not a valid ZIP archive: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt member in ZIP archive: {bad_member}")

        infos = {info.filename: info for info in zf.infolist() if not info.is_dir()}
        missing = [name for name in REQUIRED_CSV_FILES if name not in infos]
        if missing:
            raise ValueError(f"ZIP archive missing required CSV files: {missing}")

        members = []
        for name in sorted(infos):
            info = infos[name]
            members.append(
                {
                    "name": name,
                    "size_bytes": info.file_size,
                    "compressed_bytes": info.compress_size,
                    "crc32": f"{info.CRC:08x}",
                    "required": name in REQUIRED_CSV_FILES,
                    "optional": name in OPTIONAL_CSV_FILES,
                }
            )

    return {
        "size_bytes": size_bytes,
        "sha256": compute_sha256(zip_path),
        "member_count": len(members),
        "members": members,
    }


def _stream_download(url: str, dest_path: Path, timeout_seconds: float = 120.0) -> dict[str, Any]:
    """Stream-download URL to a .part file and atomically replace dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    timeout = httpx.Timeout(connect=20.0, read=timeout_seconds, write=20.0, pool=20.0)

    try:
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            with client.stream("GET", url, headers={"User-Agent": "promise-date-etl/0.1"}) as resp:
                if resp.status_code in RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(
                        f"Retryable status {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()

                content_type = resp.headers.get("content-type", "")
                expected_len_raw = resp.headers.get("content-length")
                expected_len = (
                    int(expected_len_raw)
                    if expected_len_raw and expected_len_raw.isdigit()
                    else None
                )
                etag = resp.headers.get("etag", "").strip('"') or None
                last_modified = resp.headers.get("last-modified")

                downloaded = 0
                with part_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=CHUNK_SIZE):
                        if chunk:
                            fh.write(chunk)
                            downloaded += len(chunk)

                if expected_len is not None and downloaded != expected_len:
                    raise OSError(
                        f"Incomplete download: received {downloaded} bytes, expected {expected_len}"
                    )

        # Validate before committing atomically
        zip_meta = validate_olist_zip(part_path)
        os.replace(part_path, dest_path)

        return {
            "http_status": 200,
            "content_type": content_type,
            "content_length": expected_len,
            "etag": etag,
            "last_modified": last_modified,
            **zip_meta,
        }
    except Exception:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise


def ensure_raw_dataset(
    zip_path: Path = RAW_ZIP_PATH,
    manifest_path: Path = RAW_MANIFEST_PATH,
    url: str = SOURCE_URL,
    *,
    force_download: bool = False,
    offline: bool = False,
    max_retries: int = 3,
    backoff_base_seconds: float = 2.0,
) -> dict[str, Any]:
    """Ensure a validated local Olist ZIP exists, recovering from corrupt caches."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    recovered_from_corrupt = False

    if zip_path.exists() and not force_download:
        try:
            zip_meta = validate_olist_zip(zip_path)
            if manifest_path.exists():
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                if existing.get("sha256") == zip_meta["sha256"]:
                    return existing
            manifest = _build_raw_manifest(url=url, zip_meta=zip_meta, cached=True)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            return manifest
        except (ValueError, zipfile.BadZipFile, OSError):
            if offline:
                raise
            recovered_from_corrupt = True
            try:
                zip_path.unlink()
            except OSError:
                pass

    if offline:
        raise FileNotFoundError(
            f"Offline mode requested, but valid raw ZIP was not found at {zip_path}. "
            "Run `uv run --locked python -m engine.build` with network access first."
        )

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            dl_meta = _stream_download(url=url, dest_path=zip_path)
            manifest = _build_raw_manifest(
                url=url,
                zip_meta=dl_meta,
                cached=False,
                attempts=attempt,
                recovered_from_corrupt=recovered_from_corrupt,
            )
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            return manifest
        except (
            httpx.RequestError,
            httpx.HTTPStatusError,
            OSError,
            ValueError,
            zipfile.BadZipFile,
        ) as exc:
            last_err = exc
            if (
                isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code not in RETRYABLE_STATUS_CODES
            ):
                raise
            if attempt < max_retries:
                sleep_s = backoff_base_seconds * (2 ** (attempt - 1)) + random.uniform(0.0, 0.5)
                time.sleep(sleep_s)

    raise RuntimeError(
        f"Failed to download Olist ZIP after {max_retries} attempts: {last_err}"
    ) from last_err


def _build_raw_manifest(
    *,
    url: str,
    zip_meta: dict[str, Any],
    cached: bool,
    attempts: int = 1,
    recovered_from_corrupt: bool = False,
) -> dict[str, Any]:
    """Create a credential-free manifest with no signed redirect URLs or local paths."""
    return {
        "source_name": SOURCE_NAME,
        "source_url": url,
        "source_page_url": SOURCE_PAGE_URL,
        "license": SOURCE_LICENSE,
        "attribution": SOURCE_ATTRIBUTION,
        "retrieved_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cached_reuse": cached,
        "download_attempts": attempts,
        "recovered_from_corrupt_cache": recovered_from_corrupt,
        "etag": zip_meta.get("etag"),
        "last_modified": zip_meta.get("last_modified"),
        "content_type": zip_meta.get("content_type"),
        "size_bytes": zip_meta["size_bytes"],
        "sha256": zip_meta["sha256"],
        "member_count": zip_meta["member_count"],
        "members": zip_meta["members"],
    }
