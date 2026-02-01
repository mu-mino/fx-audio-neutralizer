import sys
import os
import librosa
import soundfile as sf
from scipy.signal import fftconvolve


def load_audio(path, sr=None):
    audio, sr = librosa.load(path, sr=sr, mono=True)
    return audio, sr


def apply_ir(signal, ir):
    return fftconvolve(signal, ir, mode="same")


def main():
    if len(sys.argv) != 3:
        raise ValueError(
            "Usage: python apply_transform.py <input_audio.mp3> <learned_ir.wav>"
        )

    input_audio_path = sys.argv[1]
    ir_path = sys.argv[2]

    base, _ = os.path.splitext(input_audio_path)
    output_path = base + "_clean.wav"

    signal, sr = load_audio(input_audio_path)
    ir, _ = load_audio(ir_path, sr=sr)

    result = apply_ir(signal, ir)

    sf.write(output_path, result, sr)


if __name__ == "__main__":
    main()

# python3 -m apply "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/سورة الفاتحة (1) بصوت  القارئ الشيخ ماهر المعيقلي [AYWYtDnGJIc]_1_aligned_reverbed.wav" "/home/muhammed-emin-eser/desk/apps/y(x) = f(t(x))/learned_dereverb_fir.wav"
