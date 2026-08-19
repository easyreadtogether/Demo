"""
Simple /tmp-based file helpers.  Replaces the MinIO StorageDriver.
All files are ephemeral — lost on container restart, which is fine
for HuggingFace Spaces where each session is short-lived.
"""

import tempfile
from pathlib import Path


def save_temp_file(data: bytes, suffix: str, prefix: str = "easyread_") -> str:
    with tempfile.NamedTemporaryFile(suffix=suffix, prefix=prefix, delete=False) as f:
        f.write(data)
        return f.name


def save_docx(data: bytes) -> str:
    return save_temp_file(data, suffix=".docx")


def save_markdown(data: bytes) -> str:
    return save_temp_file(data, suffix=".md")


def save_audio_zip(data: bytes) -> str:
    return save_temp_file(data, suffix=".zip", prefix="easyread_audio_")
