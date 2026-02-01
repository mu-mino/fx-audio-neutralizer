import sys
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import fftconvolve
from scipy.signal import minimum_phase


def load_audio(path, sr=44100):
    x, sr = librosa.load(path, sr=sr, mono=True)
    x = x.astype(np.float32)
    x -= np.mean(x)
    x /= np.max(np.abs(x)) + 1e-9
    return x, sr


def average_log_spectrum(x, n_fft=2048, hop=512):
    S = librosa.stft(x, n_fft=n_fft, hop_length=hop)
    mag = np.log1p(np.abs(S))
    return np.mean(mag, axis=1)


def smooth(v, k=9):
    pad = k // 2
    v = np.pad(v, (pad, pad), mode="edge")
    return np.convolve(v, np.ones(k) / k, mode="valid")


def learn_eq_fir(clean, reverbed, sr, n_fft=2048, fir_len=2048, max_gain_db=6.0):

    sc = average_log_spectrum(clean, n_fft)
    sr_ = average_log_spectrum(reverbed, n_fft)

    diff = smooth(sc - sr_, k=11)

    # Gain limiting
    diff = np.clip(diff, -max_gain_db / 20 * np.log(10), max_gain_db / 20 * np.log(10))

    mag = np.exp(diff)
    mag /= np.max(mag)

    # Build minimum-phase FIR
    H = np.concatenate([mag, mag[-2:0:-1]])
    fir = np.fft.ifft(H).real
    fir = fir[:fir_len]

    fir = minimum_phase(np.abs(np.fft.rfft(fir)))
    fir = fir.astype(np.float32)

    fir /= np.sum(np.abs(fir)) + 1e-9
    return fir


def apply_fir(x, fir):
    y = fftconvolve(x, fir, mode="same")
    y -= np.mean(y)
    y /= np.max(np.abs(y)) + 1e-9
    return y


def main():
    if len(sys.argv) != 3:
        raise ValueError("Usage: python script.py <reverbed.mp3> <clean.mp3>")

    reverbed_path = sys.argv[1]
    clean_path = sys.argv[2]

    clean, sr = load_audio(clean_path)
    reverbed, _ = load_audio(reverbed_path, sr)

    n = min(len(clean), len(reverbed))
    clean = clean[:n]
    reverbed = reverbed[:n]

    fir = learn_eq_fir(clean, reverbed, sr)
    sf.write("learned_eq_fir.wav", fir, sr)


if __name__ == "__main__":
    main()


# python3 -m f "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/سورة الفاتحة (1) بصوت  القارئ الشيخ ماهر المعيقلي [AYWYtDnGJIc]_1_aligned_reverbed.wav" "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/clean_mahir_fatihah_aligned_clean.wav"
