from __future__ import annotations

import argparse
import os
from pathlib import Path

from .core import write_outputs
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe or translate audio/video, then label recurring speakers."
    )
    parser.add_argument("source", type=Path, help="Audio/video file or Meetily recording folder")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--speakers", type=int, default=2, help="Expected number of speakers")
    parser.add_argument(
        "--speaker-names",
        help="Comma-separated names in order of first detected appearance, e.g. Alice,Bob",
    )
    parser.add_argument("--language", help="ISO language code; omit for automatic detection")
    parser.add_argument(
        "--task", choices=("transcribe", "translate"), default="transcribe",
        help="Translate converts speech to English using Whisper",
    )
    parser.add_argument("--model", default="large-v3-turbo", help="faster-whisper model")
    parser.add_argument(
        "--backend", choices=("auto", "speechbrain", "pyannote"), default="auto"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--retranscribe", action="store_true", help="Ignore an existing Meetily transcript")
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN"))
    parser.add_argument(
        "--pyannote-model", default="pyannote/speaker-diarization-community-1"
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.speakers < 1:
        raise SystemExit("--speakers must be at least 1")
    names = [name.strip() for name in (args.speaker_names or "").split(",") if name.strip()]
    if names and len(names) != args.speakers:
        raise SystemExit("--speaker-names must contain exactly --speakers names")
    segments, metadata = run_pipeline(
        source=args.source,
        num_speakers=args.speakers,
        backend=args.backend,
        device=args.device,
        model_name=args.model,
        language=args.language,
        task=args.task,
        retranscribe=args.retranscribe,
        hf_token=args.hf_token,
        pyannote_model=args.pyannote_model,
    )
    display_names = {
        f"Speaker {index + 1}": name for index, name in enumerate(names)
    }
    metadata["display_names"] = display_names
    paths = write_outputs(args.output_dir, segments, metadata, display_names)
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

