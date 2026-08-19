"""
EasyRead TTS Service

Synthesizes Easy Read sentences to WAV audio using the Kokoro TTS model.
"""

import io
import logging
import uuid
import zipfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from kokoro import KPipeline
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

AUDIO_OUTPUT_PATH = Path("/tmp/tts")
AUDIO_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Prefer GPU; fall back to CPU transparently
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"TTS device: {device} (CUDA available: {torch.cuda.is_available()})")
if device == "cuda":
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

# Initialize pipeline once at startup — American English
logger.info("Loading Kokoro TTS pipeline...")
pipeline = KPipeline(lang_code="a", device=device)
logger.info("Kokoro TTS pipeline ready.")

api = FastAPI(title="EasyRead TTS Service", version="0.1.0")


# --- Schemas ---

class SentenceInput(BaseModel):
    id: int
    text: str


class SynthesizeRequest(BaseModel):
    sentences: List[SentenceInput]
    request_id: Optional[str] = None
    voice: str = "af_heart"
    speed: float = 1.0


class AudioFile(BaseModel):
    id: int
    filename: str


class SynthesizeResponse(BaseModel):
    request_id: str
    audio_files: List[AudioFile]


# --- Routes ---

@api.post("/synthesize", response_model=SynthesizeResponse)
def synthesize(request: SynthesizeRequest):
    """Synthesize a list of sentences to WAV audio files."""
    request_id = request.request_id or str(uuid.uuid4())
    output_dir = AUDIO_OUTPUT_PATH / request_id
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_files = []
    for sentence in request.sentences:
        filename = f"sentence_{sentence.id:03d}.wav"
        output_path = output_dir / filename

        try:
            chunks = [audio for _, _, audio in pipeline(
                sentence.text,
                voice=request.voice,
                speed=request.speed,
            )]
            audio = np.concatenate(chunks) if chunks else np.zeros(24000, dtype=np.float32)
            sf.write(str(output_path), audio, samplerate=24000)
        except Exception as e:
            logger.error(f"Failed to synthesize sentence {sentence.id}: {e}")
            # Write a short silence so the file always exists
            sf.write(str(output_path), np.zeros(24000, dtype=np.float32), samplerate=24000)

        audio_files.append(AudioFile(id=sentence.id, filename=filename))
        logger.info(f"Synthesized sentence {sentence.id} → {filename}")

    return SynthesizeResponse(request_id=request_id, audio_files=audio_files)


@api.get("/audio/{request_id}/file/{filename}")
def get_audio_file(request_id: str, filename: str):
    """Return a single WAV audio file."""
    audio_path = AUDIO_OUTPUT_PATH / request_id / filename
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(path=audio_path, media_type="audio/wav", filename=filename)


@api.get("/audio/{request_id}/export")
def export_audio_zip(request_id: str):
    """Return a ZIP archive of all WAV files for a request."""
    audio_dir = AUDIO_OUTPUT_PATH / request_id
    if not audio_dir.exists():
        raise HTTPException(status_code=404, detail="Request not found")

    wav_files = sorted(audio_dir.glob("*.wav"))
    if not wav_files:
        raise HTTPException(status_code=404, detail="No audio files found for this request")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for wav_file in wav_files:
            zf.write(wav_file, wav_file.name)
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="easyread_audio_{request_id[:8]}.zip"'
        },
    )
