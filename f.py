import sys
import os
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import fftconvolve


def load_audio(path, sr=44100):
    audio, sr = librosa.load(path, sr=sr, mono=True)
    audio = np.asarray(audio, dtype=np.float32)
    audio = audio - np.mean(audio)
    peak = np.max(np.abs(audio)) + 1e-12
    audio = audio / peak
    return audio, sr


def stft_mag_log_dist(a, b, sr, n_fft=2048, hop_length=512):
    A = librosa.stft(a, n_fft=n_fft, hop_length=hop_length, center=True)
    B = librosa.stft(b, n_fft=n_fft, hop_length=hop_length, center=True)
    Am = np.log1p(np.abs(A))
    Bm = np.log1p(np.abs(B))
    return float(np.mean((Am - Bm) ** 2))


def _smooth_freq_response(H, smooth_bins=7):
    if smooth_bins <= 1:
        return H
    k = smooth_bins
    pad = k // 2
    Hp = np.pad(H, (pad, pad), mode="edge")
    out = np.empty_like(Hp[pad:-pad])
    for i in range(len(H)):
        out[i] = np.mean(Hp[i : i + k])
    return out


def estimate_inverse_fir(
    reverbed,
    clean,
    sr,
    reg=1e-3,
    inv_reg=1e-3,
    n_fft=2048,
    hop_length=512,
    fir_len=8192,
    smooth_bins=9,
    max_gain_db=12.0,
):
    X = librosa.stft(clean, n_fft=n_fft, hop_length=hop_length, center=True)
    Y = librosa.stft(reverbed, n_fft=n_fft, hop_length=hop_length, center=True)

    # LMMSE estimate of forward transfer: H maps clean -> reverbed
    # H = (Y * conj(X)) / (|X|^2 + reg)
    denom = (np.abs(X) ** 2) + reg
    H = (Y * np.conj(X)) / denom

    # average over time to reduce instability
    H_mean = np.mean(H, axis=1)

    # optional smoothing across frequency bins
    H_mean = _smooth_freq_response(H_mean, smooth_bins=smooth_bins)

    # inverse response with regularization: G maps reverbed -> clean
    # G = conj(H) / (|H|^2 + inv_reg)
    H2 = (np.abs(H_mean) ** 2) + inv_reg
    G = np.conj(H_mean) / H2

    # limit gain to avoid noise blow-up
    mag = np.abs(G) + 1e-12
    max_mag = 10 ** (max_gain_db / 20.0)
    mag_clipped = np.minimum(mag, max_mag)
    G = G * (mag_clipped / mag)

    # build real FIR from one-sided frequency response
    fir = np.fft.irfft(G, n=n_fft).astype(np.float32)

    # make FIR stable for convolution: window + truncate + normalize
    if fir_len > len(fir):
        fir_len = len(fir)
    fir = fir[:fir_len]

    w = np.hanning(len(fir)).astype(np.float32)
    fir = fir * w

    fir = fir - np.mean(fir)
    norm = np.sqrt(np.sum(fir * fir)) + 1e-12
    fir = fir / norm

    return fir


def apply_fir(signal, fir):
    out = fftconvolve(signal, fir, mode="same").astype(np.float32)
    out = out - np.mean(out)
    peak = np.max(np.abs(out)) + 1e-12
    out = out / peak
    return out


def score_reg(
    reverbed,
    clean,
    sr,
    reg,
    inv_reg,
    n_fft,
    hop_length,
    fir_len,
    smooth_bins,
    max_gain_db,
):
    fir = estimate_inverse_fir(
        reverbed=reverbed,
        clean=clean,
        sr=sr,
        reg=reg,
        inv_reg=inv_reg,
        n_fft=n_fft,
        hop_length=hop_length,
        fir_len=fir_len,
        smooth_bins=smooth_bins,
        max_gain_db=max_gain_db,
    )
    pred = apply_fir(reverbed, fir)
    d = stft_mag_log_dist(pred, clean, sr=sr, n_fft=n_fft, hop_length=hop_length)
    return d, fir


def recursive_optimize_reg(
    reverbed,
    clean,
    sr,
    reg_start=1e-3,
    inv_reg=1e-3,
    mult=1.35,
    max_iter=30,
    n_fft=2048,
    hop_length=512,
    fir_len=8192,
    smooth_bins=9,
    max_gain_db=12.0,
):
    reg = float(reg_start)
    best_reg = reg
    best_dist = float("inf")
    best_fir = None

    for _ in range(max_iter):
        dist, fir = score_reg(
            reverbed,
            clean,
            sr,
            reg=reg,
            inv_reg=inv_reg,
            n_fft=n_fft,
            hop_length=hop_length,
            fir_len=fir_len,
            smooth_bins=smooth_bins,
            max_gain_db=max_gain_db,
        )

        if dist < best_dist:
            best_dist = dist
            best_reg = reg
            best_fir = fir
            reg = reg / mult
        else:
            reg = best_reg * mult
            dist2, fir2 = score_reg(
                reverbed,
                clean,
                sr,
                reg=reg,
                inv_reg=inv_reg,
                n_fft=n_fft,
                hop_length=hop_length,
                fir_len=fir_len,
                smooth_bins=smooth_bins,
                max_gain_db=max_gain_db,
            )
            if dist2 < best_dist:
                best_dist = dist2
                best_reg = reg
                best_fir = fir2
                reg = reg / mult
            else:
                break

    return best_fir, best_reg, best_dist


def learn_transform(
    reverbed_path,
    clean_path,
    output_fir_path,
    sr=44100,
    n_fft=2048,
    hop_length=512,
    fir_len=8192,
    smooth_bins=9,
    max_gain_db=12.0,
):
    clean, sr = load_audio(clean_path, sr=sr)
    reverbed, _ = load_audio(reverbed_path, sr=sr)

    min_len = min(len(clean), len(reverbed))
    clean = clean[:min_len]
    reverbed = reverbed[:min_len]

    fir, best_reg, _ = recursive_optimize_reg(
        reverbed=reverbed,
        clean=clean,
        sr=sr,
        reg_start=1e-3,
        inv_reg=1e-3,
        mult=1.35,
        max_iter=30,
        n_fft=n_fft,
        hop_length=hop_length,
        fir_len=fir_len,
        smooth_bins=smooth_bins,
        max_gain_db=max_gain_db,
    )

    if fir is None:
        fir = estimate_inverse_fir(
            reverbed=reverbed,
            clean=clean,
            sr=sr,
            reg=1e-3,
            inv_reg=1e-3,
            n_fft=n_fft,
            hop_length=hop_length,
            fir_len=fir_len,
            smooth_bins=smooth_bins,
            max_gain_db=max_gain_db,
        )

    sf.write(output_fir_path, fir, sr)
    return fir


def apply_learned_transform(input_audio_path, fir_path, output_path, sr=44100):
    signal, sr = load_audio(input_audio_path, sr=sr)
    fir, _ = load_audio(fir_path, sr=sr)
    out = apply_fir(signal, fir)
    sf.write(output_path, out, sr)


def main():
    if len(sys.argv) != 3:
        raise ValueError("Usage: python script.py <reverbed.mp3> <clean.mp3>")

    reverbed_path = sys.argv[1]
    clean_path = sys.argv[2]

    output_fir_path = "learned_dereverb_fir.wav"
    learn_transform(reverbed_path, clean_path, output_fir_path)


if __name__ == "__main__":
    main()

# python3 -m f "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/سورة الفاتحة (1) بصوت  القارئ الشيخ ماهر المعيقلي [AYWYtDnGJIc]_1_aligned_reverbed.wav" "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/clean_mahir_fatihah_aligned_clean.wav"
