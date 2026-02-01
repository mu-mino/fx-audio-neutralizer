import sys
import os
import numpy as np
import librosa
import soundfile as sf


def load_audio(path, sr=44100):
    x, sr = librosa.load(path, sr=sr, mono=True)
    x = np.asarray(x, dtype=np.float32)
    x = x - np.mean(x)
    peak = np.max(np.abs(x)) + 1e-12
    x = x / peak
    return x, sr


def align_by_ccat(clean, reverbed, max_shift_sec=0.25, sr=44100):
    max_shift = int(max_shift_sec * sr)
    if max_shift <= 0:
        return clean, reverbed, 0

    def norm(z):
        z = z - np.mean(z)
        n = np.sqrt(np.sum(z * z)) + 1e-12
        return z / n

    a = norm(clean)
    b = norm(reverbed)

    if len(a) > len(b):
        a = a[: len(b)]
    else:
        b = b[: len(a)]

    corr = np.correlate(b, a, mode="full")
    mid = len(corr) // 2
    lo = mid - max_shift
    hi = mid + max_shift + 1
    window = corr[lo:hi]
    shift = int(np.argmax(window) - max_shift)

    if shift > 0:
        b_aligned = b[shift:]
        a_aligned = a[: len(b_aligned)]
    elif shift < 0:
        a_aligned = a[-shift:]
        b_aligned = b[: len(a_aligned)]
    else:
        a_aligned = a
        b_aligned = b

    n = min(len(a_aligned), len(b_aligned))
    return a_aligned[:n], b_aligned[:n], shift


def align_and_save(
    reverbed_path, clean_path, out_dir=".", sr=44100, max_shift_sec=0.25
):
    clean, sr = load_audio(clean_path, sr=sr)
    reverbed, _ = load_audio(reverbed_path, sr=sr)

    clean_aligned, reverbed_aligned, shift = align_by_ccat(
        clean=clean, reverbed=reverbed, max_shift_sec=max_shift_sec, sr=sr
    )

    clean_name = (
        os.path.splitext(os.path.basename(clean_path))[0] + "_aligned_clean.wav"
    )
    rev_name = (
        os.path.splitext(os.path.basename(reverbed_path))[0] + "_aligned_reverbed.wav"
    )

    clean_out = os.path.join(out_dir, clean_name)
    rev_out = os.path.join(out_dir, rev_name)

    sf.write(clean_out, clean_aligned, sr)
    sf.write(rev_out, reverbed_aligned, sr)

    return clean_out, rev_out, shift


def main():
    if len(sys.argv) < 3 or len(sys.argv) > 5:
        raise ValueError(
            "Usage: python cut.py <reverbed.mp3> <clean.mp3> [out_dir] [max_shift_sec]"
        )

    reverbed_path = sys.argv[1]
    clean_path = sys.argv[2]
    out_dir = sys.argv[3] if len(sys.argv) >= 4 else "."
    max_shift_sec = float(sys.argv[4]) if len(sys.argv) == 5 else 0.25

    align_and_save(
        reverbed_path, clean_path, out_dir=out_dir, max_shift_sec=max_shift_sec
    )


if __name__ == "__main__":
    main()
