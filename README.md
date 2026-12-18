# Audio Transcribe & Diarize

A local-first Python CLI that:

- transcribes audio or video with [faster-whisper](https://github.com/SYSTRAN/faster-whisper);
- optionally translates speech into English;
- separates recurring speakers using voice embeddings or pyannote speaker turns;
- reuses an existing Meetily `transcripts.json` when given a Meetily recording folder;
- exports structured JSON, readable Markdown and speaker-labelled SRT captions.

The project grew from a practical workflow for processing long, mono, in-person meeting recordings.

## What “speaker detection” means

The default SpeechBrain backend converts each speech segment into an ECAPA voice embedding: a numeric representation of vocal characteristics. K-means groups similar embeddings into the expected number of speakers. Labels are numbered by first detected appearance.

This is **not identity recognition**. The software does not know who a person is. Names supplied with `--speaker-names` are display labels that you must verify by listening to the recording.

The optional pyannote backend first detects speaker turns across the timeline, then assigns transcript segments using the greatest time overlap. It is usually better for interruptions, short responses and overlapping speech.

## Requirements

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/) available on `PATH`
- Enough disk space for downloaded models

The first run downloads Whisper and speaker-embedding models and can take several minutes.

## Install

```bash
git clone https://github.com/matthewhutchings/audio-transcribe-diarize.git
cd audio-transcribe-diarize
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

On macOS, install FFmpeg with:

```bash
brew install ffmpeg
```

## Transcribe and diarize a recording

```bash
audio-transcribe-diarize meeting.mp4 \
  --speakers 2 \
  --speaker-names 'Alice,Bob' \
  --output-dir output
```

Outputs:

```text
output/
├── transcript.json
├── transcript.md
└── transcript.srt
```

## Example output

The repository includes a complete, synthetic example that contains no real meeting or personal data:

- [Readable Markdown transcript](examples/output/transcript.md)
- [Structured JSON transcript](examples/output/transcript.json)
- [Speaker-labelled SRT captions](examples/output/transcript.srt)

Markdown output looks like this:

```markdown
# Diarized transcript

**[00:00:01] Alice:** Before we choose any tools, I want to understand where the team is losing time.

**[00:00:06] Bob:** The same information is copied between email, the CRM, and our project tracker.
```

## Translate speech into English

Whisper's `translate` task produces English text from supported source languages:

```bash
audio-transcribe-diarize interview.m4a \
  --task translate \
  --speakers 2 \
  --output-dir output
```

## Process a Meetily folder

Pass the directory containing `audio.mp4`, `metadata.json` and `transcripts.json`:

```bash
audio-transcribe-diarize '/path/to/Meeting 2026-12-15' \
  --speakers 2 \
  --speaker-names 'Alice,Bob' \
  --output-dir output
```

By default, the CLI reuses Meetily's transcript timestamps. Add `--retranscribe` to generate shorter Whisper segments from the audio. Shorter segments usually improve the default embedding-based speaker assignment when the original transcript contains several voices inside one long block.

## Higher-quality pyannote diarization

Install the optional dependency:

```bash
pip install -e '.[pyannote]'
```

Accept the model's Hugging Face terms, create an access token, and keep it in your environment:

```bash
export HF_TOKEN='your-token'
audio-transcribe-diarize meeting.mp4 --backend pyannote --speakers 2
```

Never put tokens in scripts, transcripts or commits.

## Useful options

```text
--model large-v3-turbo       faster-whisper model name or local model path
--language en                source language; omit for automatic detection
--task transcribe|translate  preserve source language or translate to English
--backend auto|speechbrain|pyannote
--device auto|cpu|cuda
--speakers N                 expected number of speakers
--speaker-names A,B          verified names in first-appearance order
--retranscribe               ignore an existing Meetily transcript
```

## Accuracy and limitations

- Mono recordings rely on vocal characteristics, not separate microphone channels.
- A distant or quiet participant can be harder to cluster reliably.
- Noise, music, very short acknowledgements and similar voices can cause mistakes.
- A transcript segment containing two people can receive only one label. Use `--retranscribe` or pyannote for finer boundaries.
- Overlapping speech remains difficult. Preserve the original recording as the source of truth.
- Confirm speaker-name mappings from the opening exchange before distributing a transcript.

## Privacy and responsible use

Record, transcribe and analyse people only with the consent and lawful basis required where you operate. Voice recordings and transcripts may contain personal, confidential or biometric-adjacent information. Protect output files, minimise retention, and do not use this project to identify, track or surveil people.

Model inference runs locally after model downloads. Review the model providers' licences and terms before commercial or regulated use.

## Development

```bash
pip install -e '.[dev]'
pytest -q
ruff check .
```

## Licence

MIT. See [LICENSE](LICENSE).
