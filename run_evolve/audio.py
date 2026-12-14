"""PCM decoding and finite envelopes for the motion/audio preview proxy."""

import wave
import numpy as np


def read_wav(path, start=0.0, dur=None):
    """Read mono PCM in signed-16-bit amplitude units, supporting 8/16/24/32 bit."""
    with wave.open(str(path), "rb") as stream:
        sr, frames, channels = (
            stream.getframerate(),
            stream.getnframes(),
            stream.getnchannels(),
        )
        width = stream.getsampwidth()
        first = min(frames, int(max(0.0, start) * sr))
        stream.setpos(first)
        count = (
            frames - first
            if dur is None
            else min(frames - first, int(max(0.0, dur) * sr))
        )
        data = stream.readframes(count)
    if width == 1:
        x = (np.frombuffer(data, np.uint8).astype(np.float32) - 128) * 256
    elif width in (2, 4):
        x = np.frombuffer(data, dtype="<i2" if width == 2 else "<i4").astype(np.float32)
        x /= 1 if width == 2 else 65536
    elif width == 3:
        octets = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
        packed = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        x = ((packed ^ 0x800000) - 0x800000).astype(np.float32) / 256
    else:
        raise ValueError(f"Unsupported PCM sample width: {width}")
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return x, sr


def wav_env(path, n, start=0.0, dur=None):
    if n < 0:
        raise ValueError("Envelope length must be nonnegative")
    x, _ = read_wav(path, start, dur)
    if n == 0 or x.size == 0:
        return np.zeros(n, np.float32)
    # Preserve the original binning on ordinary audio; zero-pad short tails.
    hop = max(1, len(x) // n)
    samples = np.zeros(n * hop, np.float32)
    samples[: min(len(x), len(samples))] = x[: len(samples)]
    env = np.sqrt(np.mean(samples.reshape(n, hop) ** 2, axis=1) + 1e-8)
    env -= env.min()
    env /= env.max() + 1e-8
    return env
