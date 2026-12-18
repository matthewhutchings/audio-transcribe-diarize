from audio_transcribe_diarize.core import (
    assign_turns,
    format_timestamp,
    normalise_segments,
    render_markdown,
    render_srt,
)


def test_normalises_meetily_segments():
    result = normalise_segments(
        [{"audio_start_time": 1.5, "audio_end_time": 3.0, "text": " Hello "}]
    )
    assert result[0]["start"] == 1.5
    assert result[0]["end"] == 3.0
    assert result[0]["text"] == "Hello"


def test_assigns_speaker_by_largest_overlap():
    segments = normalise_segments([{"start": 0, "end": 4, "text": "Hello"}])
    enriched, labels = assign_turns(
        segments, [(0, 1, "raw-a"), (1, 4, "raw-b")]
    )
    assert enriched[0]["speaker"] == "Speaker 1"
    assert labels == {"raw-b": "Speaker 1"}


def test_renders_named_outputs():
    segments = [
        {"start": 0.0, "end": 1.0, "text": "Hello", "speaker": "Speaker 1"},
        {"start": 1.0, "end": 2.0, "text": "World", "speaker": "Speaker 1"},
    ]
    markdown = render_markdown(segments, {"Speaker 1": "Alice"})
    srt = render_srt(segments, {"Speaker 1": "Alice"})
    assert "[00:00:00] Alice" in markdown
    assert "Hello World" in markdown
    assert "Alice: Hello" in srt


def test_formats_long_timestamp():
    assert format_timestamp(3661) == "01:01:01"

