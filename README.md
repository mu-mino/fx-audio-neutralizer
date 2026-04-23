# y(x) = f(t(x)) — Audio Effect Neutralizer

Learns a spectral correction FIR filter from a clean/effected audio pair and applies it to neutralize audio effects (reverb, EQ coloring). Intended to produce calm, sleep-friendly output from processed recordings.

## Concept

```
y(x) = f(t(x))
```

- `t(x)` — effected (dirty) audio  
- `f` — from clean input-audio learned FIR correction filter  
- `y(x)` — cleaned output

The filter is derived by comparing the average log spectra of the clean and dirty signals, smoothing the difference, and converting it to a minimum-phase FIR. Applied via FFT convolution, followed by FFmpeg loudness normalization.

## Pipeline

```
Step 1 (optional):  cut.py  — align reverbed + clean reference pair by cross-correlation
Step 2a:            main.py — learn filter + apply to single file
Step 2b:            all.py  — learn filter + apply to entire directory (parallel)
Step 3 (optional):  apply.py — apply pre-learned filter to a new file
```

## Scripts

### `cut.py` — Alignment Preprocessor

Aligns a reverbed and clean reference pair by cross-correlation and saves trimmed output.

```bash
python3 cut.py <reverbed.wav> <clean.wav> [out_dir] [max_shift_sec]
```

### `main.py` — Learn + Apply (Single File)

Learns EQ FIR from dirty/clean pair, applies to dirty file.

```bash
python3 main.py <dirty.mp3> <clean.mp3>
# Output: <dirty>_clean.wav
```

### `all.py` — Learn + Apply (Batch)

Learns filter from reference pair, applies to all `.mp3` files in a directory.

```bash
# Learn and apply:
python3 all.py <dirty.mp3> <clean.mp3> <mp3_dir> [--workers N] [--outdir DIR] [--func learned_fir.wav]

# Apply existing filter:
python3 all.py <dirty.mp3> <clean.mp3> <mp3_dir> --use-existing learned_fir.wav [--workers N] [--outdir DIR]
```

### `apply.py` — Apply Existing Filter (Single File)

Applies a pre-learned FIR filter to a single input file. Pure Python (no FFmpeg), includes spectral denoising.

```bash
python3 apply.py <input.mp3> <learned_fir.wav> <output.wav>
```

## Requirements

```bash
pip install -r requirements.txt
# Also requires: ffmpeg (system package)
```

Dependencies: `numpy`, `scipy`, `librosa`, `soundfile`, `pydub`

## Filter Learning Details

- Computes average log magnitude spectrum for both signals via STFT
- Smooths spectral difference (default: 15 bins)
- Clips gain to ±6 dB per bin
- Converts to minimum-phase FIR (length: 2048 samples @ 44100 Hz)
- Post-processing: highpass @ 40 Hz, spectral noise gate, loudnorm (EBU R128: -16 LUFS)
