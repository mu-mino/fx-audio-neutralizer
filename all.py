import os
import sys
import glob
import tempfile
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import librosa
import soundfile as sf
from scipy.signal import fftconvolve
from scipy.signal import minimum_phase


# -------------------- Utils --------------------


def _run(cmd):
    return subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def load_audio(path, sr=44100):
    x, sr = librosa.load(path, sr=sr, mono=True)
    x = x.astype(np.float32)
    x -= np.mean(x)
    x /= np.max(np.abs(x)) + 1e-9
    return x, sr


def save_wav(path, x, sr, subtype="FLOAT"):
    x = x.astype(np.float32)
    x -= np.mean(x)
    peak = np.max(np.abs(x)) + 1e-9
    x = x / peak
    sf.write(path, x, sr, subtype=subtype)


def smooth(v, k=11):
    if k <= 1:
        return v
    pad = k // 2
    vp = np.pad(v, (pad, pad), mode="edge")
    return np.convolve(vp, np.ones(k, dtype=np.float32) / k, mode="valid")


def average_log_spectrum(x, n_fft=2048, hop=512):
    S = librosa.stft(x, n_fft=n_fft, hop_length=hop, center=True)
    mag = np.log1p(np.abs(S))
    return np.mean(mag, axis=1)


def align_by_ccat(clean, dirty, max_shift_sec=0.25, sr=44100):
    max_shift = int(max_shift_sec * sr)
    if max_shift <= 0:
        n = min(len(clean), len(dirty))
        return clean[:n], dirty[:n], 0

    def norm(z):
        z = z - np.mean(z)
        z = z / (np.sqrt(np.sum(z * z)) + 1e-12)
        return z

    a = norm(clean)
    b = norm(dirty)

    n0 = min(len(a), len(b))
    a = a[:n0]
    b = b[:n0]

    corr = np.correlate(b, a, mode="full")
    mid = len(corr) // 2
    lo = mid - max_shift
    hi = mid + max_shift + 1
    w = corr[lo:hi]
    shift = int(np.argmax(w) - max_shift)

    if shift > 0:
        b2 = b[shift:]
        a2 = a[: len(b2)]
    elif shift < 0:
        a2 = a[-shift:]
        b2 = b[: len(a2)]
    else:
        a2 = a
        b2 = b

    n = min(len(a2), len(b2))
    return a2[:n], b2[:n], shift


def rms_normalize(x, target_db=-16.0):
    rms = np.sqrt(np.mean(x * x)) + 1e-9
    target = 10 ** (target_db / 20.0)
    g = target / rms
    y = x * g
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


def normalize_ir(fir):
    fir = fir.astype(np.float32)
    fir -= np.mean(fir)
    s = np.sum(np.abs(fir)) + 1e-9
    fir = fir / s
    peak = np.max(np.abs(fir)) + 1e-9
    fir = fir / peak
    return fir


# -------------------- Learn (stable EQ-style function) --------------------


def learn_eq_fir(
    clean, dirty, sr, n_fft=2048, hop=512, fir_len=2048, smooth_bins=15, max_gain_db=6.0
):
    sc = average_log_spectrum(clean, n_fft=n_fft, hop=hop)
    sd = average_log_spectrum(dirty, n_fft=n_fft, hop=hop)

    diff = sc - sd
    diff = smooth(diff, k=smooth_bins)

    lim = (max_gain_db / 20.0) * np.log(10.0)
    diff = np.clip(diff, -lim, lim)

    mag = np.exp(diff).astype(np.float32)
    mag = mag / (np.max(mag) + 1e-9)

    H = np.concatenate([mag, mag[-2:0:-1]])
    fir_lin = np.fft.ifft(H).real.astype(np.float32)
    fir_lin = fir_lin[:fir_len]

    F = np.abs(np.fft.rfft(fir_lin)) + 1e-9
    fir = minimum_phase(F).astype(np.float32)

    fir = fir / (np.sum(np.abs(fir)) + 1e-9)
    return fir


# -------------------- Apply + FFmpeg post --------------------


def apply_fir(signal, fir):
    y = fftconvolve(signal, fir, mode="same").astype(np.float32)
    y -= np.mean(y)
    peak = np.max(np.abs(y)) + 1e-9
    y /= peak
    return y


def ffmpeg_post(in_wav, out_wav, sr=44100):
    af = (
        "highpass=f=40,"
        "afftdn=nr=18:nf=-40,"
        "loudnorm=I=-16:LRA=11:TP=-1.5,"
        "alimiter=limit=0.98"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        in_wav,
        "-af",
        af,
        "-ar",
        str(sr),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        out_wav,
    ]
    r = _run(cmd)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip())


# -------------------- Entry points --------------------
# Mode A: learn function (fir) if it doesn't exist
# Mode B: use existing function (fir) and apply to directory


def learn_and_save_function(dirty_path, clean_path, out_fir_path, sr=44100):
    clean, sr = load_audio(clean_path, sr=sr)
    dirty, _ = load_audio(dirty_path, sr=sr)

    clean_a, dirty_a, _ = align_by_ccat(clean, dirty, max_shift_sec=0.25, sr=sr)

    fir = learn_eq_fir(
        clean_a,
        dirty_a,
        sr=sr,
        n_fft=2048,
        hop=512,
        fir_len=2048,
        smooth_bins=15,
        max_gain_db=6.0,
    )

    fir = normalize_ir(fir)
    sf.write(out_fir_path, fir, sr, subtype="FLOAT")
    return out_fir_path


def apply_function_to_file(mp3_path, fir, sr, out_dir):
    base = os.path.splitext(os.path.basename(mp3_path))[0]
    out_path = os.path.join(out_dir, base + "_clean.wav")

    x, _ = load_audio(mp3_path, sr=sr)
    y = apply_fir(x, fir)
    y = rms_normalize(y, target_db=-16.0)

    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "tmp.wav")
        save_wav(tmp, y, sr, subtype="FLOAT")
        ffmpeg_post(tmp, out_path, sr=sr)

    return out_path


def apply_function_to_directory(
    fir_path, mp3_dir, out_dir=None, workers=None, sr=44100
):
    if out_dir is None:
        out_dir = os.path.join(mp3_dir, "cleaned_out")
    os.makedirs(out_dir, exist_ok=True)

    fir, fir_sr = sf.read(fir_path, dtype="float32", always_2d=False)
    if fir.ndim > 1:
        fir = np.mean(fir, axis=1)
    if fir_sr != sr:
        sr = int(fir_sr)
    fir = normalize_ir(fir)

    mp3s = sorted(glob.glob(os.path.join(mp3_dir, "*.mp3")))
    if not mp3s:
        return []

    if workers is None:
        workers = min(8, (os.cpu_count() or 4))

    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(apply_function_to_file, p, fir, sr, out_dir) for p in mp3s]
        for f in as_completed(futs):
            results.append(f.result())

    return results


def main():
    if len(sys.argv) < 4:
        raise ValueError(
            "Usage:\n"
            "  Learn+Apply: python script.py <dirty.mp3> <clean.mp3> <mp3_dir> [--workers N] [--outdir DIR] [--func learned_func.wav]\n"
            # "  ApplyOnly :  python script.py <dirty.mp3> <clean.mp3> <mp3_dir> --use-existing <func.wav> [--workers N] [--outdir DIR]\n"
        )

    dirty_path = sys.argv[1]
    clean_path = sys.argv[2]
    mp3_dir = sys.argv[3]

    workers = None
    out_dir = None
    func_path = "learned_function.wav"
    use_existing = False

    i = 4
    while i < len(sys.argv):
        a = sys.argv[i]
        if a == "--workers":
            workers = int(sys.argv[i + 1])
            i += 2
        elif a == "--outdir":
            out_dir = sys.argv[i + 1]
            i += 2
        elif a == "--func":
            func_path = sys.argv[i + 1]
            i += 2
        elif a == "--use-existing":
            use_existing = True
            func_path = sys.argv[i + 1]
            i += 2
        else:
            raise ValueError(f"Unknown argument: {a}")

    if not use_existing:
        learn_and_save_function(dirty_path, clean_path, func_path)

    apply_function_to_directory(func_path, mp3_dir, out_dir=out_dir, workers=workers)


if __name__ == "__main__":
    main()
# Learn+Apply:
# python3 -m all "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/سورة الفاتحة (1) بصوت  القارئ الشيخ ماهر المعيقلي [AYWYtDnGJIc]_1_aligned_reverbed.wav" "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/clean_mahir_fatihah_aligned_clean.wav" "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/mahir_mp3" --workers 12 --outdir "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/cleaned_outputs" --func "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/learned_eq_fir.wav"
# ApplyOnly:
# python3 -m all "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/سورة الفاتحة (1) بصوت  القارئ الشيخ ماهر المعيقلي [AYWYtDnGJIc]_1_aligned_reverbed.wav" "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/clean_mahir_fatihah_aligned_clean.wav" "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/mahir_mp3" --use-existing "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/learned_eq_fir.wav" --workers 4 --outdir "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/cleaned_outputs"
