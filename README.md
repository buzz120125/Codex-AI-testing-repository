# Audio Batch Transcription Script

This repository includes `transcribe_audio_batch.py`, a script that:

1. Asks for a folder containing audio files
2. Asks for a start/end index like `1, 60`
3. Transcribes that file range with OpenAI Whisper
4. Writes a text file with transcripts

## Install

```bash
pip install openai-whisper
```

> Note: `openai-whisper` may require `ffmpeg` to be installed on your machine.

## Run

```bash
python transcribe_audio_batch.py
```

The script saves output as:

```text
<your-folder>/transcripts_<start>_<end>.txt
```
