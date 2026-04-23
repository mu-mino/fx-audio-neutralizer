import sys
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import fftconvolve, butter, filtfilt

# -------------------- I/O --------------------


def load_audio(path, sr=44100):
    x, sr = librosa.load(path, sr=sr, mono=True)
    x = x.astype(np.float32)
    x -= np.mean(x)
    peak = np.max(np.abs(x)) + 1e-9
    x /= peak
    return x, sr


# -------------------- Filters --------------------


def highpass(x, sr, cutoff=40.0, order=2):
    b, a = butter(order, cutoff / (sr * 0.5), btype="highpass")
    return filtfilt(b, a, x).astype(np.float32)


# -------------------- Denoise (spectral gate) --------------------


def spectral_denoise(x, sr, n_fft=2048, hop=512, noise_percentile=15, gate_db=12):
    S = librosa.stft(x, n_fft=n_fft, hop_length=hop, center=True)
    mag = np.abs(S)
    phase = np.exp(1j * np.angle(S))

    noise_floor = np.percentile(mag, noise_percentile, axis=1, keepdims=True)
    gate = noise_floor * (10 ** (gate_db / 20.0))

    mag_d = np.maximum(mag - gate, 0.0)
    S_d = mag_d * phase

    y = librosa.istft(S_d, hop_length=hop, length=len(x))
    return y.astype(np.float32)


# -------------------- Gain / Loudness --------------------


def rms_normalize(x, target_db=-16.0):
    rms = np.sqrt(np.mean(x * x)) + 1e-9
    target = 10 ** (target_db / 20.0)
    g = target / rms
    y = x * g
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 1.0:
        y /= peak
    return y.astype(np.float32)


# -------------------- FIR Apply --------------------


def apply_fir_clean(signal, fir, sr):
    y = fftconvolve(signal, fir, mode="same").astype(np.float32)
    y -= np.mean(y)
    y = highpass(y, sr, cutoff=40.0)
    y = spectral_denoise(y, sr)
    y = rms_normalize(y, target_db=-16.0)
    return y


# -------------------- Main --------------------


def main():
    if len(sys.argv) != 4:
        raise ValueError(
            "Usage: python apply_clean.py <input.mp3> <learned_fir.wav> <output.wav>"
        )

    input_path = sys.argv[1]
    fir_path = sys.argv[2]
    output_path = sys.argv[3]

    x, sr = load_audio(input_path)
    fir, _ = load_audio(fir_path, sr=sr)

    y = apply_fir_clean(x, fir, sr)
    sf.write(output_path, y, sr)


if __name__ == "__main__":
    main()


# python3 -m apply "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/سورة الفاتحة (1) بصوت  القارئ الشيخ ماهر المعيقلي [AYWYtDnGJIc]_1_aligned_reverbed.wav" "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/learned_eq_fir.wav"
