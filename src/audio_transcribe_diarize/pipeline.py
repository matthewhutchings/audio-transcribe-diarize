from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .core import assign_turns, normalise_segments


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    # SpeechBrain support on MPS varies, so CPU is the safe portable default.
    return "cpu"


def resolve_input(source: Path, retranscribe: bool = False) -> tuple[Path, list[dict[str, Any]] | None]:
    source = source.expanduser().resolve()
    if source.is_file():
        return source, None
    if not source.is_dir():
        raise FileNotFoundError(source)
    metadata_path = source / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    audio = source / metadata.get("audio_file", "audio.mp4")
    if not audio.is_file():
        candidates = [*source.glob("*.mp4"), *source.glob("*.m4a"), *source.glob("*.wav")]
        if not candidates:
            raise FileNotFoundError(f"No audio/video file found in {source}")
        audio = candidates[0]
    transcript_path = source / metadata.get("transcript_file", "transcripts.json")
    if retranscribe or not transcript_path.is_file():
        return audio, None
    payload = json.loads(transcript_path.read_text(encoding="utf-8"))
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        return audio, None
    return audio, normalise_segments(raw_segments)


def transcribe(
    audio: Path,
    model_name: str,
    device: str,
    language: str | None,
    task: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from faster_whisper import WhisperModel

    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    generated, info = model.transcribe(
        str(audio),
        language=language,
        task=task,
        beam_size=5,
        vad_filter=True,
        word_timestamps=False,
    )
    segments = [
        {
            "id": f"segment-{index}",
            "start": float(item.start),
            "end": float(item.end),
            "text": item.text.strip(),
            "confidence": round(float(__import__("math").exp(item.avg_logprob)), 4),
        }
        for index, item in enumerate(generated)
        if item.text.strip()
    ]
    return segments, {
        "transcription_model": model_name,
        "detected_language": info.language,
        "language_probability": info.language_probability,
        "task": task,
    }


def _make_wav(audio: Path, destination: Path) -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required and was not found on PATH")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(audio),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(destination),
        ],
        check=True,
    )


def speechbrain_diarize(
    audio: Path, segments: list[dict[str, Any]], device: str, num_speakers: int
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    import numpy as np
    import torch
    import torchaudio
    from sklearn.cluster import KMeans
    from speechbrain.inference.speaker import EncoderClassifier

    with tempfile.TemporaryDirectory(prefix="audio-diarize-") as temp:
        wav = Path(temp) / "audio.wav"
        _make_wav(audio, wav)
        waveform, sample_rate = torchaudio.load(str(wav))
    model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(Path.home() / ".cache" / "speechbrain" / "spkrec-ecapa-voxceleb"),
        run_opts={"device": device},
    )
    candidates: list[int] = []
    embeddings: list[Any] = []
    for index, segment in enumerate(segments):
        start = max(0, int(float(segment["start"]) * sample_rate))
        end = min(waveform.shape[1], int(float(segment["end"]) * sample_rate))
        if (end - start) / sample_rate < 0.8:
            continue
        with torch.inference_mode():
            embedding = (
                model.encode_batch(waveform[:, start:end].to(device)).squeeze().cpu().numpy()
            )
        norm = np.linalg.norm(embedding)
        if norm:
            embedding = embedding / norm
        candidates.append(index)
        embeddings.append(embedding)
    if len(embeddings) < num_speakers:
        raise RuntimeError(f"Only {len(embeddings)} usable segments for {num_speakers} speakers")
    clusters = KMeans(n_clusters=num_speakers, n_init=20, random_state=42).fit_predict(
        np.vstack(embeddings)
    )
    by_index = dict(zip(candidates, map(int, clusters)))
    first_seen: dict[int, int] = {}
    for index in candidates:
        first_seen.setdefault(by_index[index], index)
    names = {
        cluster: f"Speaker {position + 1}"
        for position, cluster in enumerate(sorted(first_seen, key=first_seen.get))
    }
    result: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        cluster = by_index.get(index)
        if cluster is None:
            nearest = min(candidates, key=lambda candidate: abs(candidate - index))
            cluster = by_index[nearest]
        result.append({**segment, "speaker": names[cluster], "speaker_overlap_seconds": None})
    return result, {str(cluster): name for cluster, name in names.items()}


def pyannote_diarize(
    audio: Path,
    segments: list[dict[str, Any]],
    device: str,
    num_speakers: int,
    token: str | None,
    model_name: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(model_name, token=token)
    if pipeline is None:
        raise RuntimeError("Unable to load pyannote model; check model access and HF_TOKEN")
    pipeline.to(torch.device(device))
    output = pipeline(str(audio), num_speakers=num_speakers)
    annotation = getattr(output, "speaker_diarization", output)
    turns = [
        (float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    return assign_turns(segments, turns)


def run_pipeline(
    source: Path,
    num_speakers: int,
    backend: str,
    device: str,
    model_name: str,
    language: str | None,
    task: str,
    retranscribe: bool,
    hf_token: str | None = None,
    pyannote_model: str = "pyannote/speaker-diarization-community-1",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    audio, segments = resolve_input(source, retranscribe=retranscribe)
    selected_device = choose_device(device)
    transcription_meta: dict[str, Any] = {"transcription": "reused"}
    if segments is None:
        segments, transcription_meta = transcribe(
            audio, model_name, selected_device, language, task
        )
    selected_backend = backend
    if selected_backend == "auto":
        selected_backend = "pyannote" if (hf_token or os.getenv("HF_TOKEN")) else "speechbrain"
    if selected_backend == "pyannote":
        enriched, mapping = pyannote_diarize(
            audio,
            segments,
            selected_device,
            num_speakers,
            hf_token or os.getenv("HF_TOKEN"),
            pyannote_model,
        )
    else:
        enriched, mapping = speechbrain_diarize(
            audio, segments, selected_device, num_speakers
        )
    return enriched, {
        **transcription_meta,
        "source": str(source),
        "audio": str(audio),
        "diarization_backend": selected_backend,
        "num_speakers": num_speakers,
        "raw_label_mapping": mapping,
    }

