#!/usr/bin/env python3
"""Batch transcribe audio files to text using OpenAI Whisper.

This script prompts for:
1. The folder containing audio files
2. A start and end index (1-based, inclusive)

It then transcribes the selected files and writes all transcripts into a
single text file named `transcripts_<start>_<end>.txt` inside that folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import whisper

AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".flac",
    ".aac",
    ".ogg",
    ".wma",
    ".webm",
}


def list_audio_files(folder: Path) -> list[Path]:
    """Return audio files in stable sorted order."""
    return sorted(
        [
            file_path
            for file_path in folder.iterdir()
            if file_path.is_file() and file_path.suffix.lower() in AUDIO_EXTENSIONS
        ],
        key=lambda p: p.name.lower(),
    )


def parse_range(user_value: str) -> tuple[int, int]:
    """Parse index range from user input.

    Accepts either "start,end" or two values separated by whitespace.
    """
    cleaned = user_value.replace(",", " ").split()
    if len(cleaned) != 2:
        raise ValueError("Please provide exactly two numbers, e.g. '1, 60'.")

    start, end = map(int, cleaned)
    if start < 1 or end < 1:
        raise ValueError("Start and end must both be >= 1.")
    if start > end:
        raise ValueError("Start must be less than or equal to end.")

    return start, end


def transcribe_files(files: Iterable[Path], model: whisper.Whisper) -> list[tuple[Path, str]]:
    """Transcribe each file and return (path, transcript) tuples."""
    transcripts: list[tuple[Path, str]] = []
    for file_path in files:
        print(f"Transcribing: {file_path.name}")
        result = model.transcribe(str(file_path))
        text = result.get("text", "").strip()
        transcripts.append((file_path, text))
    return transcripts


def write_output(output_path: Path, transcripts: list[tuple[Path, str]]) -> None:
    """Write all transcripts to a single text file."""
    with output_path.open("w", encoding="utf-8") as output_file:
        for index, (file_path, text) in enumerate(transcripts, start=1):
            output_file.write(f"[{index}] {file_path.name}\n")
            output_file.write(text if text else "(No text recognized)")
            output_file.write("\n\n")


def main() -> None:
    folder_input = input("Enter folder path containing audio files: ").strip()
    folder = Path(folder_input).expanduser().resolve()

    if not folder.exists() or not folder.is_dir():
        raise SystemExit(f"Invalid folder path: {folder}")

    audio_files = list_audio_files(folder)
    if not audio_files:
        raise SystemExit(f"No supported audio files found in: {folder}")

    print(f"Found {len(audio_files)} audio file(s).")
    range_input = input("Enter start and end index (e.g. 1, 60): ").strip()

    try:
        start, end = parse_range(range_input)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    if end > len(audio_files):
        raise SystemExit(
            f"End index {end} is out of range. There are only {len(audio_files)} files."
        )

    selected_files = audio_files[start - 1 : end]

    print("Loading Whisper model (base)...")
    model = whisper.load_model("base")

    transcripts = transcribe_files(selected_files, model)

    output_path = folder / f"transcripts_{start}_{end}.txt"
    write_output(output_path, transcripts)

    print(f"Done. Transcript saved to: {output_path}")


if __name__ == "__main__":
    main()
