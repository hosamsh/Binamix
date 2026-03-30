"""
realtime_mic_demo.py
--------------------
Live microphone → binaural headphones demo using ``sounddevice``.

``sounddevice`` is an **optional** dependency — this script exits gracefully
if it is not installed.

Install the optional dependency with::

    pip install sounddevice

Usage
-----
    python examples/realtime_mic_demo.py [subject_id] [az_sweep_hz]

Parameters
----------
subject_id : str, optional
    SADIE subject ID (default ``H3``).
az_sweep_hz : float, optional
    Azimuth sweep rate in revolutions/second (default 0.25).
    Set to 0 to hold azimuth at 0°.

Press Ctrl-C to stop.
"""

import sys
import os

# ---- optional dependency guard ----
try:
    import sounddevice as sd
except ImportError:
    print(
        "[realtime_mic_demo] 'sounddevice' is not installed.\n"
        "Install it with:  pip install sounddevice\n"
        "This demo requires sounddevice for live mic I/O."
    )
    sys.exit(0)

import math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from binamix.realtime_binaural import RealtimeBinauralRenderer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAMPLE_RATE  = 48000
BLOCK_SIZE   = 480          # 10 ms — matches WebRTC frame size
IR_TYPE      = "HRIR"       # HRIR is strongly recommended for live use
SPEAKER_LAYOUT = "none"
CROSSFADE_MS = 20.0


def main():
    subject_id  = sys.argv[1] if len(sys.argv) >= 2 else "H3"
    az_sweep_hz = float(sys.argv[2]) if len(sys.argv) >= 3 else 0.25

    print(f"[mic_demo] subject={subject_id}  sweep={az_sweep_hz} rev/s  "
          f"block={BLOCK_SIZE}  sr={SAMPLE_RATE}")

    renderer = RealtimeBinauralRenderer(
        subject_id=subject_id,
        sample_rate=SAMPLE_RATE,
        ir_type=IR_TYPE,
        speaker_layout=SPEAKER_LAYOUT,
        block_size=BLOCK_SIZE,
        crossfade_ms=CROSSFADE_MS,
    )

    # Pre-warm the cache before opening streams
    print("[mic_demo] Pre-warming IR cache …")
    for az in range(0, 360, 15):
        renderer.preload(float(az), 0.0)
    print("[mic_demo] Cache ready. Starting audio stream …\nPress Ctrl-C to stop.")

    block_counter = [0]   # mutable cell for the closure

    def audio_callback(indata, outdata, frames, time_info, status):
        if status:
            print(f"[mic_demo] PortAudio status: {status}", file=sys.stderr)

        # indata shape: (frames, 1)  — mono mic
        x_mono = indata[:, 0].astype(np.float32)

        t_block = block_counter[0] * BLOCK_SIZE / SAMPLE_RATE
        azimuth = (az_sweep_hz * 360.0 * t_block) % 360.0
        block_counter[0] += 1

        y_lr = renderer.process_block(x_mono, azimuth=azimuth, elevation=0.0)
        # y_lr shape: (2, frames) — stack into (frames, 2)
        outdata[:] = y_lr.T

    try:
        with sd.Stream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            channels=(1, 2),           # 1 input (mic), 2 output (headphones)
            callback=audio_callback,
        ):
            while True:
                sd.sleep(1000)         # keep alive; Ctrl-C breaks the loop
    except KeyboardInterrupt:
        print("\n[mic_demo] Stopped.")


if __name__ == "__main__":
    main()
