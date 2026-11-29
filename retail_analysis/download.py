"""Download the exact observed UCI release into memory, without storing raw data."""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile

SOURCE_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
EXPECTED_SIZE = 23_715_478
EXPECTED_SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
MEMBER_NAME = "Online Retail.xlsx"


def verify_bytes(data: bytes, expected_size: int = EXPECTED_SIZE,
                 expected_sha256: str = EXPECTED_SHA256) -> str:
    """Compare actual downloaded bytes to the release fixed in this project."""
    size = len(data)
    digest = hashlib.sha256(data).hexdigest()
    if size != expected_size:
        raise ValueError(f"Unexpected archive size: {size} bytes, expected {expected_size}")
    if digest != expected_sha256:
        raise ValueError(f"Unexpected SHA-256: {digest}, expected {expected_sha256}")
    return digest


def download_archive() -> tuple[bytes, dict]:
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "uci-retail-portfolio/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        # A strict bound prevents an unexpected server response from exhausting memory.
        data = response.read(EXPECTED_SIZE + 1)
        final_url = response.geturl()
        status = response.status
    digest = verify_bytes(data)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.namelist()
        if members != [MEMBER_NAME]:
            raise ValueError(f"Unexpected ZIP members: {members!r}")
        bad = archive.testzip()
        if bad:
            raise ValueError(f"ZIP CRC error in {bad}")
    return data, {"url": SOURCE_URL, "final_url": final_url, "http_status": status,
                  "size_bytes": len(data), "sha256": digest, "zip_member": MEMBER_NAME}


def excel_bytes(archive_bytes: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        return archive.read(MEMBER_NAME)


if __name__ == "__main__":
    _, info = download_archive()
    print(f"UCI archive verified: {info['size_bytes']:,} bytes; SHA-256 {info['sha256']}")
    print("The archive was held in memory and was not saved.")
