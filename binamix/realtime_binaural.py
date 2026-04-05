"""
realtime_binaural.py
--------------------
Real-time / streaming binaural renderer built on top of the existing
`binamix.sadie_utilities` offline IR generation pipeline.

Public classes
--------------
RealtimeIRProvider
    Wraps ``generate_sadie_ir()`` with an in-memory cache.
    *Off-thread* callers use ``preload()`` / ``get_ir()`` to populate the
    cache (disk I/O is allowed there).
    The *audio-callback* path calls ``get_ir_cached()`` which returns
    ``None`` instantly on a cache miss — no disk I/O, no blocking.

RealtimeBinauralRenderer
    Stateful block processor:
        y_lr = renderer.process_block(x_mono, azimuth, elevation)

    Rules for the audio-callback path (``process_block``):
    - IRs are **never** built on demand inside ``process_block``.
    - On a cache miss the current IR is kept unchanged (no switch, no block).
    - Silence (zeros) is returned only if no IR has been preloaded at all.
    - When a cached IR is available for the new position a click-free
      crossfade is started automatically.

Usage
-----
    from binamix.realtime_binaural import RealtimeBinauralRenderer

    renderer = RealtimeBinauralRenderer(
        subject_id='H3',
        sample_rate=48000,
        ir_type='HRIR',          # 'HRIR' or 'BRIR'
        speaker_layout='none',
        block_size=480,
    )

    # Pre-warm the cache BEFORE starting the audio loop:
    renderer.preload(0.0, 0.0)      # initial position
    renderer.preload(45.0, 0.0)     # any other expected positions

    # Inside your audio loop (no disk I/O happens here):
    y_lr = renderer.process_block(x_mono, azimuth=45.0, elevation=0.0)
    # y_lr.shape == (2, 480)
"""

import time
import numpy as np
from binamix.realtime_convolution import OverlapSaveConvolver

# ---------------------------------------------------------------------------
# Lazy import of the heavy offline pipeline so that importing this module does
# not trigger the SADIE dataset presence check when the dataset is absent.
# ---------------------------------------------------------------------------
_sadie = None


def _get_sadie():
    global _sadie
    if _sadie is None:
        import binamix.sadie_utilities as _su
        _sadie = _su
    return _sadie


# ---------------------------------------------------------------------------
# RealtimeIRProvider
# ---------------------------------------------------------------------------

class RealtimeIRProvider:
    """
    Cache-backed wrapper around ``generate_sadie_ir()``.

    Parameters
    ----------
    subject_id : str
        SADIE subject ID, e.g. ``'H3'``.
    sample_rate : int
        Audio sample rate (44100 / 48000 / 96000).
    ir_type : str
        ``'HRIR'`` or ``'BRIR'``.
    speaker_layout : str
        Speaker layout passed to ``generate_sadie_ir()`` (e.g. ``'none'``).
    mode : str
        Interpolation mode for ``generate_sadie_ir()`` (default ``'nearest'``
        for speed; use ``'auto'`` for higher quality).
    az_resolution : float
        Azimuth quantisation step in degrees (0 = no quantisation).
    el_resolution : float
        Elevation quantisation step in degrees (0 = no quantisation).
    min_rebuild_interval : float
        Minimum time (seconds) between successive IR rebuilds for the same
        quantised angle.  Prevents bursting expensive computations.
    cache_size : int
        Maximum number of (az, el) pairs kept in the LRU IR cache.
    """

    def __init__(
        self,
        subject_id: str,
        sample_rate: int,
        ir_type: str,
        speaker_layout: str = "none",
        mode: str = "nearest",
        az_resolution: float = 5.0,
        el_resolution: float = 5.0,
        min_rebuild_interval: float = 0.02,
        cache_size: int = 256,
    ):
        self.subject_id = subject_id
        self.sample_rate = sample_rate
        self.ir_type = ir_type
        self.speaker_layout = speaker_layout
        self.mode = mode
        self.az_resolution = az_resolution
        self.el_resolution = el_resolution
        self.min_rebuild_interval = min_rebuild_interval

        # IR cache: (az_q, el_q) → (ir_L, ir_R) as float32 arrays
        self._cache: dict = {}
        self._cache_size = cache_size
        # Timestamps of last rebuild per key (for rate-limiting)
        self._last_built: dict = {}

    # ------------------------------------------------------------------

    def _quantise(self, az: float, el: float):
        """Round az/el to the configured grid."""
        if self.az_resolution > 0:
            az = round(az / self.az_resolution) * self.az_resolution
        if self.el_resolution > 0:
            el = round(el / self.el_resolution) * self.el_resolution
        # Keep azimuth in [0, 360)
        az = az % 360.0
        return float(az), float(el)

    def get_ir_cached(self, azimuth: float, elevation: float):
        """
        Return a cached ``(ir_L, ir_R)`` pair — **never** triggers disk I/O.

        This is the only method that should be called from the audio-callback
        path.  If the IR for the requested position is not yet in the cache
        (i.e. ``preload()`` has not been called for it), ``None`` is returned
        immediately so that the caller can decide how to handle the miss
        (e.g. keep the current IR, output silence).

        Parameters
        ----------
        azimuth, elevation : float
            Requested position in degrees.

        Returns
        -------
        (ir_L, ir_R) : tuple of ndarray or None
            Cached IR arrays (float32) or ``None`` on cache miss.
        """
        az_q, el_q = self._quantise(azimuth, elevation)
        return self._cache.get((az_q, el_q), None)

    def get_ir(self, azimuth: float, elevation: float):
        """
        Return a cached ``(ir_L, ir_R)`` pair, building it if necessary.

        .. warning::
            This method may perform disk I/O (via ``librosa.load`` inside
            ``generate_sadie_ir``).  **Do not call it from the audio-callback
            path.**  Use ``preload()`` (off-thread) to populate the cache,
            then ``get_ir_cached()`` inside the callback.

        Returns
        -------
        ir_L, ir_R : ndarray, shape (M,)  float32
        """
        az_q, el_q = self._quantise(azimuth, elevation)
        key = (az_q, el_q)
        now = time.monotonic()

        if key in self._cache:
            # Rate-limit re-requests (cache is already populated)
            return self._cache[key]

        # Check rebuild rate-limit (e.g. rapid sweeping through uncached angles)
        if key in self._last_built:
            elapsed = now - self._last_built[key]
            if elapsed < self.min_rebuild_interval:
                # Return nearest cached entry if we can't rebuild yet
                if self._cache:
                    return next(iter(self._cache.values()))

        # Build the IR (disk I/O happens here — NOT in the audio callback)
        su = _get_sadie()
        ir = su.generate_sadie_ir(
            self.subject_id,
            self.sample_rate,
            self.ir_type,
            self.speaker_layout,
            az_q,
            el_q,
            mode=self.mode,
            verbose=False,
        )
        ir_L = np.asarray(ir[0], dtype=np.float32)
        ir_R = np.asarray(ir[1], dtype=np.float32)

        self._last_built[key] = now

        # Evict oldest entry if cache is full
        if len(self._cache) >= self._cache_size:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]

        self._cache[key] = (ir_L, ir_R)
        return ir_L, ir_R

    def preload(self, azimuth: float, elevation: float) -> None:
        """Force-load the IR for a position so the audio path stays cache-hot."""
        self.get_ir(azimuth, elevation)

    def clear_cache(self) -> None:
        """Flush the in-memory IR cache."""
        self._cache.clear()
        self._last_built.clear()


# ---------------------------------------------------------------------------
# RealtimeBinauralRenderer
# ---------------------------------------------------------------------------

class RealtimeBinauralRenderer:
    """
    Block-by-block binaural renderer with click-free IR switching.

    Parameters
    ----------
    subject_id : str
        SADIE subject ID, e.g. ``'H3'``.
    sample_rate : int
        Audio sample rate in Hz (default 48000).
    ir_type : str
        ``'HRIR'`` or ``'BRIR'`` (default ``'HRIR'``).
    speaker_layout : str
        Speaker layout (default ``'none'``).
    block_size : int
        Number of samples per processing block (default 480 = 10 ms @ 48 kHz).
    crossfade_ms : float
        Crossfade duration in milliseconds when the IR changes (default 20 ms).
    ir_provider_kwargs : dict, optional
        Extra keyword arguments forwarded to :class:`RealtimeIRProvider`.

    Example
    -------
    >>> renderer = RealtimeBinauralRenderer('H3', sample_rate=48000)
    >>> y_lr = renderer.process_block(x_mono, azimuth=45.0, elevation=0.0)
    >>> assert y_lr.shape == (2, 480)
    """

    def __init__(
        self,
        subject_id: str,
        sample_rate: int = 48000,
        ir_type: str = "HRIR",
        speaker_layout: str = "none",
        block_size: int = 480,
        crossfade_ms: float = 20.0,
        ir_provider_kwargs: dict = None,
    ):
        self.subject_id = subject_id
        self.sample_rate = sample_rate
        self.ir_type = ir_type
        self.speaker_layout = speaker_layout
        self.block_size = block_size

        crossfade_samples = int(crossfade_ms * sample_rate / 1000.0)
        # Clamp to a sensible range
        self._crossfade_samples = max(1, crossfade_samples)

        provider_kw = ir_provider_kwargs or {}
        self._provider = RealtimeIRProvider(
            subject_id=subject_id,
            sample_rate=sample_rate,
            ir_type=ir_type,
            speaker_layout=speaker_layout,
            **provider_kw,
        )

        # Current IR state — convolvers are created lazily on the first call
        self._cur_L: OverlapSaveConvolver = None
        self._cur_R: OverlapSaveConvolver = None
        # Next (pending) convolvers during a crossfade
        self._nxt_L: OverlapSaveConvolver = None
        self._nxt_R: OverlapSaveConvolver = None

        # Track the active angle (quantised by the provider)
        self._cur_az: float = None
        self._cur_el: float = None

        # Crossfade state
        self._xfade_pos: int = 0       # samples elapsed in current crossfade
        self._xfade_len: int = 0       # total crossfade length (0 = none)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_convolvers(self, ir_L: np.ndarray, ir_R: np.ndarray):
        conv_L = OverlapSaveConvolver(ir_L, self.block_size)
        conv_R = OverlapSaveConvolver(ir_R, self.block_size)
        return conv_L, conv_R

    def _position_changed(self, az: float, el: float) -> bool:
        """Return True if the (quantised) position differs from the current one."""
        az_q, el_q = self._provider._quantise(az, el)
        return (az_q, el_q) != (self._cur_az, self._cur_el)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def ir_provider(self) -> RealtimeIRProvider:
        """Access the underlying :class:`RealtimeIRProvider`."""
        return self._provider

    def preload(self, azimuth: float, elevation: float) -> None:
        """Pre-warm the IR cache for a given position (safe to call off-thread)."""
        self._provider.preload(azimuth, elevation)

    def reset(self) -> None:
        """Clear all internal state (silence buffers, reset crossfade)."""
        if self._cur_L is not None:
            self._cur_L.reset()
            self._cur_R.reset()
        if self._nxt_L is not None:
            self._nxt_L.reset()
            self._nxt_R.reset()
        self._xfade_pos = 0
        self._xfade_len = 0

    def process_block(
        self,
        x: np.ndarray,
        azimuth: float = 0.0,
        elevation: float = 0.0,
    ) -> np.ndarray:
        """
        Process one block of mono audio and return binaural stereo.

        Parameters
        ----------
        x : array_like, shape (block_size,)
            Mono input samples.
        azimuth : float
            Source azimuth in degrees [0, 360).
        elevation : float
            Source elevation in degrees [-90, 90].

        Returns
        -------
        y_lr : ndarray, shape (2, block_size), dtype float32
            Left (row 0) and right (row 1) binaural output.
        """
        x = np.asarray(x, dtype=np.float32)
        if len(x) != self.block_size:
            raise ValueError(
                f"Expected block of {self.block_size} samples, got {len(x)}"
            )

        # ---- First call: initialise convolvers from cache only ----------
        if self._cur_L is None:
            cached = self._provider.get_ir_cached(azimuth, elevation)
            if cached is None:
                # No IR preloaded yet — output silence; caller must preload first
                return np.zeros((2, self.block_size), dtype=np.float32)
            ir_L, ir_R = cached
            self._cur_L, self._cur_R = self._make_convolvers(ir_L, ir_R)
            az_q, el_q = self._provider._quantise(azimuth, elevation)
            self._cur_az, self._cur_el = az_q, el_q

        # ---- IR switch: only if cached; skip silently on cache miss -----
        elif self._position_changed(azimuth, elevation) and self._xfade_len == 0:
            cached = self._provider.get_ir_cached(azimuth, elevation)
            if cached is not None:
                ir_L, ir_R = cached
                az_q, el_q = self._provider._quantise(azimuth, elevation)

                # Build "next" convolvers from the cached IR
                self._nxt_L, self._nxt_R = self._make_convolvers(ir_L, ir_R)
                # Seed overlap from current convolvers (size-safe copy)
                copy_len = min(len(self._nxt_L._overlap), len(self._cur_L._overlap))
                self._nxt_L._overlap[-copy_len:] = self._cur_L._overlap[-copy_len:]
                self._nxt_R._overlap[-copy_len:] = self._cur_R._overlap[-copy_len:]

                self._xfade_pos = 0
                self._xfade_len = self._crossfade_samples
                self._cur_az, self._cur_el = az_q, el_q
            # else: cache miss — keep current IR, do not block

        # ---- Process through current convolvers ----------------------
        out_L = self._cur_L.process_block(x)
        out_R = self._cur_R.process_block(x)

        # ---- Crossfade if active ------------------------------------
        if self._xfade_len > 0:
            nxt_L = self._nxt_L.process_block(x)
            nxt_R = self._nxt_R.process_block(x)

            # Build per-sample fade ramps for this block
            start = self._xfade_pos
            end = min(start + self.block_size, self._xfade_len)
            ramp = np.linspace(start, end, self.block_size, endpoint=False)
            alpha = np.clip(ramp / self._xfade_len, 0.0, 1.0).astype(np.float32)

            out_L = (1.0 - alpha) * out_L + alpha * nxt_L
            out_R = (1.0 - alpha) * out_R + alpha * nxt_R

            self._xfade_pos += self.block_size

            if self._xfade_pos >= self._xfade_len:
                # Crossfade complete — swap to next
                self._cur_L, self._cur_R = self._nxt_L, self._nxt_R
                self._nxt_L = self._nxt_R = None
                self._xfade_pos = 0
                self._xfade_len = 0

        return np.vstack([out_L, out_R])
