from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import librosa


def load_audio(path, sr=16000):
    audio, _ = librosa.load(str(path), sr=sr, mono=True)
    return audio


def save_audio(path, audio, sr=16000):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr)


def record_microphone(duration, sr=16000):
    try:
        import sounddevice as sd
        audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
        sd.wait()
        return audio.flatten()
    except Exception as e:
        print(f"Microphone recording failed: {e}")
        return None


def get_audio_duration(path):
    audio = load_audio(path)
    return len(audio) / 16000


def resample_audio(audio, orig_sr, target_sr=16000):
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
