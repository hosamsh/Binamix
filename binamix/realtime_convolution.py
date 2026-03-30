"""
realtime_convolution.py
-----------------------
Stateful, streaming FIR convolution via the overlap-save (OLS) algorithm.

Each `OverlapSaveConvolver` instance keeps the tail of the previous block so
that convolution is continuous across block boundaries with zero extra latency
(the output block is exactly `block_size` samples long).

Suitable for both short HRIRs (256 taps) and long BRIRs (≈ 14 400 taps at 48 kHz).
"""

import numpy as np


class OverlapSaveConvolver:
    """
    Streaming mono→mono FIR convolution, overlap-save method.

    Parameters
    ----------
    ir : array_like, shape (M,)
        Impulse response (single channel, length M).
    block_size : int
        Number of new input samples per block (B).

    Notes
    -----
    The FFT frame length N is chosen as the next power-of-two ≥ (M - 1 + B).
    The internal overlap buffer holds (N - B) samples = (M - 1) samples.
    """

    def __init__(self, ir: np.ndarray, block_size: int):
        ir = np.asarray(ir, dtype=np.float64)
        self._block_size = block_size
        self._ir_len = len(ir)

        # FFT frame length: next power-of-two ≥ (ir_len - 1 + block_size)
        min_fft = (self._ir_len - 1) + block_size
        self._fft_size = 1 << (min_fft - 1).bit_length()

        # Overlap length (= ir_len - 1 samples carried over between blocks)
        self._ola_len = self._fft_size - block_size

        # Pre-compute the IR's FFT (zero-padded to fft_size)
        ir_padded = np.zeros(self._fft_size, dtype=np.float64)
        ir_padded[: self._ir_len] = ir
        self._IR_freq = np.fft.rfft(ir_padded)

        # Overlap buffer (initialised to zeros → causal start)
        self._overlap = np.zeros(self._ola_len, dtype=np.float64)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def ir_len(self) -> int:
        return self._ir_len

    def reset(self) -> None:
        """Clear internal state (silence the tail from previous blocks)."""
        self._overlap[:] = 0.0

    def set_ir(self, ir: np.ndarray) -> None:
        """
        Replace the impulse response in-place.

        If the new IR has a different length the FFT frame is rebuilt,
        but the overlap buffer is preserved so that the audio stream
        remains continuous (though a brief transient may occur at the
        changeover — use `RealtimeBinauralRenderer`'s crossfade for
        click-free switching).
        """
        ir = np.asarray(ir, dtype=np.float64)
        new_ir_len = len(ir)

        min_fft = (new_ir_len - 1) + self._block_size
        new_fft_size = 1 << (min_fft - 1).bit_length()
        new_ola_len = new_fft_size - self._block_size

        if new_fft_size != self._fft_size:
            # Resize overlap buffer, preserving as much state as possible
            old_overlap = self._overlap
            self._overlap = np.zeros(new_ola_len, dtype=np.float64)
            copy_len = min(len(old_overlap), new_ola_len)
            self._overlap[-copy_len:] = old_overlap[-copy_len:]
            self._fft_size = new_fft_size
            self._ola_len = new_ola_len

        self._ir_len = new_ir_len
        ir_padded = np.zeros(self._fft_size, dtype=np.float64)
        ir_padded[:new_ir_len] = ir
        self._IR_freq = np.fft.rfft(ir_padded)

    def process_block(self, x: np.ndarray) -> np.ndarray:
        """
        Process one block of audio.

        Parameters
        ----------
        x : array_like, shape (block_size,)
            New mono input samples.

        Returns
        -------
        y : ndarray, shape (block_size,)
            Convolved output samples, time-aligned with the input
            (causal — no look-ahead).
        """
        x = np.asarray(x, dtype=np.float64)
        if len(x) != self._block_size:
            raise ValueError(
                f"Expected block of {self._block_size} samples, got {len(x)}"
            )

        # Build the OLS frame: [overlap | new_samples]
        frame = np.empty(self._fft_size, dtype=np.float64)
        frame[: self._ola_len] = self._overlap
        frame[self._ola_len :] = x

        # Frequency-domain multiply
        Y = np.fft.rfft(frame) * self._IR_freq
        y_full = np.fft.irfft(Y)

        # Save new overlap tail
        self._overlap[:] = frame[self._block_size :]

        # Return only the last block_size samples (the valid OLS output)
        return y_full[self._fft_size - self._block_size :].astype(np.float32)
