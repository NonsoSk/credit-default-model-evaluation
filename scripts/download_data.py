"""Download the loan file from Zenodo and verify it.

Usage:
    uv run python scripts/download_data.py

Source: "Lending Club loan dataset for granting models", Zenodo record 11295916
(CC-BY-4.0). See data/README.md.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

from creditmodel.data import RAW_MD5, RAW_NAME, RAW_SHA256, file_digest

URL = f"https://zenodo.org/records/11295916/files/{RAW_NAME}?download=1"
TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "zenodo" / RAW_NAME


def main() -> None:
    if TARGET.exists() and file_digest(TARGET, "sha256") == RAW_SHA256:
        print(f"{TARGET.name} already present and verified.")
        return
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} (about 167 MB)")
    urllib.request.urlretrieve(URL, TARGET)  # noqa: S310
    md5 = file_digest(TARGET, "md5")
    sha = file_digest(TARGET, "sha256")
    if md5 != RAW_MD5 or sha != RAW_SHA256:
        TARGET.unlink()
        raise SystemExit(f"Checksum mismatch (md5 {md5}). File removed.")
    print("Downloaded and verified against the published MD5 and the recorded SHA-256.")


if __name__ == "__main__":
    main()
