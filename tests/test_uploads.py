from pathlib import Path

from gridstore.uploads import (
    clear_last_upload,
    last_upload_info,
    load_last_upload,
    save_last_upload,
)


def test_last_upload_persists_bytes_and_filename(tmp_path: Path):
    csv_bytes = b"timestamp;price\n2024-01-01 00:00;42,5\n"

    save_last_upload(csv_bytes, "smard-export.csv", tmp_path)

    assert load_last_upload(tmp_path) == csv_bytes
    info = last_upload_info(tmp_path)
    assert info["filename"] == "smard-export.csv"
    assert info["uploaded_at"]


def test_clear_last_upload_removes_saved_file(tmp_path: Path):
    save_last_upload(b"timestamp,price\n2024-01-01,42\n", "prices.csv", tmp_path)

    clear_last_upload(tmp_path)

    assert load_last_upload(tmp_path) is None
    assert last_upload_info(tmp_path) is None
