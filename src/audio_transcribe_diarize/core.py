from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    """Return the overlap in seconds between two time ranges."""
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def format_timestamp(seconds: float) -> str:
    total = max(0, round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def normalise_segments(raw: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalise Whisper- or Meetily-style segments to a common schema."""
    result: list[dict[str, Any]] = []
    for index, segment in enumerate(raw):
        start = segment.get("start", segment.get("audio_start_time"))
        end = segment.get("end", segment.get("audio_end_time"))
        if start is None or end is None:
            raise ValueError(f"Segment {index} is missing start/end timestamps")
        result.append(
            {
                **segment,
                "id": segment.get("id", f"segment-{index}"),
                "start": float(start),
                "end": float(end),
                "text": str(segment.get("text", "")).strip(),
            }
        )
    return result


def assign_turns(
    segments: list[dict[str, Any]], turns: list[tuple[float, float, str]]
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Assign each transcript segment to the speaker with the greatest overlap."""
    if not turns:
        raise ValueError("Diarization produced no speaker turns")
    labels: dict[str, str] = {}
    previous_raw: str | None = None
    enriched: list[dict[str, Any]] = []
    for segment in segments:
        start, end = float(segment["start"]), float(segment["end"])
        totals: dict[str, float] = {}
        for turn_start, turn_end, raw_speaker in turns:
            seconds = overlap(start, end, turn_start, turn_end)
            if seconds:
                totals[raw_speaker] = totals.get(raw_speaker, 0.0) + seconds
        if totals:
            raw_speaker = max(totals, key=totals.get)
        elif previous_raw is not None:
            raw_speaker = previous_raw
        else:
            midpoint = (start + end) / 2
            raw_speaker = min(
                turns, key=lambda item: min(abs(midpoint - item[0]), abs(midpoint - item[1]))
            )[2]
        labels.setdefault(raw_speaker, f"Speaker {len(labels) + 1}")
        previous_raw = raw_speaker
        enriched.append(
            {
                **segment,
                "speaker": labels[raw_speaker],
                "speaker_overlap_seconds": round(totals.get(raw_speaker, 0.0), 3),
            }
        )
    return enriched, labels


def render_markdown(
    segments: list[dict[str, Any]], display_names: dict[str, str] | None = None
) -> str:
    display_names = display_names or {}
    lines = ["# Diarized transcript", ""]
    active: str | None = None
    buffer: list[str] = []
    turn_start = 0.0

    def flush() -> None:
        if active is not None and buffer:
            name = display_names.get(active, active)
            lines.append(f"**[{format_timestamp(turn_start)}] {name}:** {' '.join(buffer).strip()}")
            lines.append("")

    for segment in segments:
        speaker = str(segment.get("speaker", "Speaker"))
        if speaker != active:
            flush()
            active = speaker
            turn_start = float(segment["start"])
            buffer = []
        if segment.get("text"):
            buffer.append(str(segment["text"]).strip())
    flush()
    return "\n".join(lines).rstrip() + "\n"


def render_srt(segments: list[dict[str, Any]], display_names: dict[str, str] | None = None) -> str:
    display_names = display_names or {}

    def stamp(seconds: float) -> str:
        milliseconds = round(max(0, seconds) * 1000)
        hours, remainder = divmod(milliseconds, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        secs, millis = divmod(remainder, 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    blocks: list[str] = []
    for index, segment in enumerate(segments, 1):
        speaker = str(segment.get("speaker", "Speaker"))
        name = display_names.get(speaker, speaker)
        blocks.append(
            f"{index}\n{stamp(float(segment['start']))} --> {stamp(float(segment['end']))}\n"
            f"{name}: {str(segment.get('text', '')).strip()}"
        )
    return "\n\n".join(blocks).rstrip() + "\n"


def write_outputs(
    output_dir: Path,
    segments: list[dict[str, Any]],
    metadata: dict[str, Any],
    display_names: dict[str, str],
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "transcript.json"
    markdown_path = output_dir / "transcript.md"
    srt_path = output_dir / "transcript.srt"
    json_path.write_text(
        json.dumps({"metadata": metadata, "segments": segments}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(segments, display_names), encoding="utf-8")
    srt_path.write_text(render_srt(segments, display_names), encoding="utf-8")
    return json_path, markdown_path, srt_path

