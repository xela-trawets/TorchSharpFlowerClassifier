import tempfile
import os
import torch
import torchaudio
import torchaudio.transforms as T

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"TorchAudio {torchaudio.__version__} running on: {device}")

# 1. Generate 1 second of 440 Hz stereo audio at 16 kHz
sample_rate = 16000
t = torch.linspace(0, 1, sample_rate)
sine_wave = 0.5 * torch.sin(2 * torch.pi * 440.0 * t)
waveform = torch.stack([sine_wave, sine_wave])  # Shape: [2, 16000]

# 2. Save and reload via TorchAudio I/O backend
with tempfile.TemporaryDirectory() as tmpdir:
    wav_path = os.path.join(tmpdir, "test_tone.wav")
    torchaudio.save(wav_path, waveform, sample_rate)
    loaded_waveform, loaded_sr = torchaudio.load(wav_path)

assert loaded_sr == sample_rate
assert torch.allclose(waveform, loaded_waveform, atol=1e-4)
print(f"I/O roundtrip passed — shape: {tuple(loaded_waveform.shape)}, sr: {loaded_sr}")

# 3. Compute a MelSpectrogram on GPU/CPU
mel_transform = T.MelSpectrogram(
    sample_rate=sample_rate,
    n_fft=1024,
    hop_length=256,
    n_mels=64,
).to(device)

mel_spec = mel_transform(loaded_waveform.to(device))
print(f"MelSpectrogram passed — shape: {tuple(mel_spec.shape)}, device: {mel_spec.device}")