"""
realtime_file_demo.py
---------------------
Stream a WAV file through the RealtimeBinauralRenderer block-by-block,
modulating azimuth rapidly to stress-test click-free IR switching.

Usage
-----
    python examples/realtime_file_demo.py [input.wav] [output.wav] [subject_id]

Defaults
--------
    input   : synthetic 5-second sine-sweep at 48 kHz (no real file needed)
    output  : realtime_binaural_out.wav  (in current directory)
    subject : H3
"""

import sys
import os
import math
import numpy as np
import soundfile as sf

# Allow running from repository root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from binamix.realtime_binaural import RealtimeBinauralRenderer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAMPLE_RATE = 48000
BLOCK_SIZE = 480          # 10 ms @ 48 kHz
SUBJECT_ID = "H3"
IR_TYPE = "HRIR"          # 'HRIR' or 'BRIR'
SPEAKER_LAYOUT = "none"
CROSSFADE_MS = 20.0

# Azimuth sweep: a full 360° rotation every 2 seconds → fast enough to trigger
# many IR-switch crossfades and expose any click artefacts.
AZ_SWEEP_HZ = 0.5        # revolutions per second


def generate_test_signal(duration_s: float, sample_rate: int) -> np.ndarray:
    """Return a mono sine sweep 100 Hz→4 kHz as a test signal."""
    n = int(duration_s * sample_rate)
    t = np.linspace(0, duration_s, n, endpoint=False)
    f0, f1 = 100.0, 4000.0
    phase = 2 * math.pi * (f0 * t + 0.5 * (f1 - f0) / duration_s * t ** 2)
    return 0.5 * np.sin(phase).astype(np.float32)


def main():
    # -----------------------------------------------------------------------
    # Input audio
    # -----------------------------------------------------------------------
    if len(sys.argv) >= 2:
        input_path = sys.argv[1]
        audio, sr = sf.read(input_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio[:, 0]          # take left channel if stereo
        if sr != SAMPLE_RATE:
            try:
                import soxr
            except ImportError:
                raise ImportError(
                    "The input file has a sample rate of {sr} Hz but this demo requires "
                    f"{SAMPLE_RATE} Hz.  Install 'soxr' to enable resampling:\n"
                    "    pip install soxr"
                )
            audio = soxr.resample(audio, sr, SAMPLE_RATE, quality="HQ")
        print(f"Loaded '{input_path}'  ({len(audio)} samples @ {SAMPLE_RATE} Hz)")
    else:
        duration = 5.0
        audio = generate_test_signal(duration, SAMPLE_RATE)
        print(f"Using synthetic {duration}s sine-sweep @ {SAMPLE_RATE} Hz")

    # -----------------------------------------------------------------------
    # Output path
    # -----------------------------------------------------------------------
    output_path = sys.argv[2] if len(sys.argv) >= 3 else "realtime_binaural_out.wav"

    # -----------------------------------------------------------------------
    # Subject ID override
    # -----------------------------------------------------------------------
    subject_id = sys.argv[3] if len(sys.argv) >= 4 else SUBJECT_ID

    # -----------------------------------------------------------------------
    # Build renderer
    # -----------------------------------------------------------------------
    print(f"Building renderer  subject={subject_id}  ir_type={IR_TYPE}  "
          f"block={BLOCK_SIZE}  xfade={CROSSFADE_MS}ms …")

    renderer = RealtimeBinauralRenderer(
        subject_id=subject_id,
        sample_rate=SAMPLE_RATE,
        ir_type=IR_TYPE,
        speaker_layout=SPEAKER_LAYOUT,
        block_size=BLOCK_SIZE,
        crossfade_ms=CROSSFADE_MS,
    )

    # Pre-warm the cache for a few common angles so the first blocks don't stall
    print("Pre-warming IR cache …")
    for az in range(0, 360, 30):
        renderer.preload(float(az), 0.0)
    print("Cache warm-up done.")

    # -----------------------------------------------------------------------
    # Stream in blocks
    # -----------------------------------------------------------------------
    n_samples = len(audio)
    n_blocks = (n_samples + BLOCK_SIZE - 1) // BLOCK_SIZE   # ceiling division
    output_blocks = []

    print(f"Processing {n_blocks} blocks of {BLOCK_SIZE} samples …")
    for i in range(n_blocks):
        start = i * BLOCK_SIZE
        end = start + BLOCK_SIZE
        block = audio[start:end]

        # Zero-pad the last (possibly short) block
        if len(block) < BLOCK_SIZE:
            block = np.pad(block, (0, BLOCK_SIZE - len(block)))

        # Compute azimuth: sweeping at AZ_SWEEP_HZ revolutions/s
        t_block = i * BLOCK_SIZE / SAMPLE_RATE
        azimuth = (AZ_SWEEP_HZ * 360.0 * t_block) % 360.0

        y_lr = renderer.process_block(block, azimuth=azimuth, elevation=0.0)
        output_blocks.append(y_lr)

    # -----------------------------------------------------------------------
    # Write output
    # -----------------------------------------------------------------------
    # Concatenate and trim to original length
    out = np.concatenate(output_blocks, axis=1)         # (2, total_samples)
    out = out[:, :n_samples]                             # trim padding
    out = np.clip(out.T, -1.0, 1.0)                     # (n_samples, 2), clipped

    sf.write(output_path, out, SAMPLE_RATE, subtype="PCM_24")
    print(f"Wrote binaural output → '{output_path}'  "
          f"({out.shape[0]} samples, 2 ch, {SAMPLE_RATE} Hz)")


if __name__ == "__main__":
    main()
