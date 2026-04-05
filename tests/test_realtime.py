"""
test_realtime.py
----------------
Lightweight, self-contained unit tests for the realtime streaming modules.

These tests do NOT require the SADIE dataset; they validate:
 - OverlapSaveConvolver: shape continuity, zero-IR passthrough, state reset
 - RealtimeBinauralRenderer: block shape, crossfade mechanics (using a mock provider)

Run with pytest or directly:
    pytest tests/test_realtime.py -v
    python tests/test_realtime.py
"""

import math
import numpy as np
import sys
import os

# Allow running from repo root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from binamix.realtime_convolution import OverlapSaveConvolver
from binamix.realtime_binaural import RealtimeBinauralRenderer, RealtimeIRProvider


# ===========================================================================
# OverlapSaveConvolver tests
# ===========================================================================

def test_olsconv_output_shape():
    """Output block must be exactly block_size samples."""
    block_size = 480
    ir = np.random.randn(256).astype(np.float32)
    conv = OverlapSaveConvolver(ir, block_size)
    x = np.random.randn(block_size).astype(np.float32)
    y = conv.process_block(x)
    assert y.shape == (block_size,), f"Expected ({block_size},), got {y.shape}"
    print("PASS  test_olsconv_output_shape")


def test_olsconv_wrong_block_raises():
    """Feeding a block of wrong size should raise ValueError."""
    conv = OverlapSaveConvolver(np.ones(64), 480)
    try:
        conv.process_block(np.ones(100))
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("PASS  test_olsconv_wrong_block_raises")


def test_olsconv_delta_ir_passthrough():
    """Convolving with a unit impulse should return the input (after the causal delay)."""
    block_size = 64
    # Delta IR: [1, 0, 0, …]
    ir = np.zeros(32, dtype=np.float32)
    ir[0] = 1.0
    conv = OverlapSaveConvolver(ir, block_size)

    x = np.random.randn(block_size).astype(np.float32)
    y = conv.process_block(x)
    np.testing.assert_allclose(y, x, atol=1e-5)
    print("PASS  test_olsconv_delta_ir_passthrough")


def test_olsconv_streaming_continuity():
    """Result of streaming block-by-block must match one-shot offline convolution."""
    block_size = 128
    ir_len = 64
    n_blocks = 8
    total = block_size * n_blocks

    rng = np.random.default_rng(42)
    ir = rng.standard_normal(ir_len).astype(np.float64)
    x = rng.standard_normal(total).astype(np.float64)

    # Offline full convolution (reference)
    ref = np.convolve(x, ir)[:total]

    # Streaming
    conv = OverlapSaveConvolver(ir, block_size)
    streaming_out = np.empty(total)
    for i in range(n_blocks):
        block = x[i * block_size : (i + 1) * block_size]
        streaming_out[i * block_size : (i + 1) * block_size] = conv.process_block(block)

    # The OLS output should be very close to the offline reference.
    # The first (ir_len - 1) samples may differ slightly due to causal boundary.
    np.testing.assert_allclose(
        streaming_out[ir_len:], ref[ir_len:], atol=1e-5
    )
    print("PASS  test_olsconv_streaming_continuity")


def test_olsconv_reset_clears_state():
    """After reset(), output should be as if the convolver was freshly created."""
    block_size = 64
    ir = np.random.randn(32).astype(np.float32)
    conv = OverlapSaveConvolver(ir, block_size)

    # Run one block to build up state
    conv.process_block(np.random.randn(block_size).astype(np.float32))

    # Reset and run a silent block
    conv.reset()
    x_zeros = np.zeros(block_size, dtype=np.float32)
    y = conv.process_block(x_zeros)

    # After reset, feeding zeros should yield (near) zeros
    np.testing.assert_allclose(y, 0.0, atol=1e-6)
    print("PASS  test_olsconv_reset_clears_state")


def test_olsconv_long_ir():
    """Verify correctness with a long IR (BRIR-length ≈ 14 400 taps)."""
    block_size = 480
    ir_len = 14400
    n_blocks = 4

    rng = np.random.default_rng(7)
    ir = rng.standard_normal(ir_len).astype(np.float64) * 0.01
    x = rng.standard_normal(block_size * n_blocks).astype(np.float64)

    ref = np.convolve(x, ir)[:block_size * n_blocks]

    conv = OverlapSaveConvolver(ir, block_size)
    out = np.empty_like(x)
    for i in range(n_blocks):
        s, e = i * block_size, (i + 1) * block_size
        out[s:e] = conv.process_block(x[s:e])

    # Check the portion after the IR has fully loaded
    np.testing.assert_allclose(out[ir_len:], ref[ir_len:], atol=1e-5)
    print("PASS  test_olsconv_long_ir")


# ===========================================================================
# RealtimeBinauralRenderer tests (mock SADIE — no dataset required)
# ===========================================================================

def _make_mock_renderer(block_size=480, crossfade_ms=20.0):
    """
    Build a RealtimeBinauralRenderer but monkey-patch the IR provider so it
    returns synthetic IRs without hitting disk.

    By default all angles are considered "cached" (simulating a fully
    pre-warmed provider).  Pass ``cached_angles`` as an explicit set of
    quantised (az, el) pairs to simulate partial cache population.
    """
    renderer = RealtimeBinauralRenderer.__new__(RealtimeBinauralRenderer)
    renderer.subject_id = "MOCK"
    renderer.sample_rate = 48000
    renderer.ir_type = "HRIR"
    renderer.speaker_layout = "none"
    renderer.block_size = block_size

    crossfade_samples = int(crossfade_ms * 48000 / 1000.0)
    renderer._crossfade_samples = max(1, crossfade_samples)

    # Minimal mock provider
    class MockProvider:
        def __init__(self):
            self._az_res = 5.0
            self._el_res = 5.0
            # None = all angles cached (no restrictions);
            # set  = only these specific (az_q, el_q) pairs are considered cached
            self._cached_angles = None

        def set_cached_angles(self, angles):
            """Restrict which angles are treated as cached (None = all cached)."""
            self._cached_angles = angles

        def _quantise(self, az, el):
            az_q = round(az / self._az_res) * self._az_res % 360.0
            el_q = round(el / self._el_res) * self._el_res
            return float(az_q), float(el_q)

        def _make_ir(self):
            ir = np.zeros(256, dtype=np.float32)
            ir[0] = 0.5
            return ir.copy(), ir.copy()

        def get_ir_cached(self, az, el):
            """Audio-callback-safe: returns None on cache miss, no disk I/O."""
            az_q, el_q = self._quantise(az, el)
            if self._cached_angles is not None and (az_q, el_q) not in self._cached_angles:
                return None
            return self._make_ir()

        def get_ir(self, az, el):
            """Off-thread build path (may do I/O in real code)."""
            return self._make_ir()

        def preload(self, az, el):
            pass

    renderer._provider = MockProvider()
    renderer._cur_L = None
    renderer._cur_R = None
    renderer._nxt_L = None
    renderer._nxt_R = None
    renderer._cur_az = None
    renderer._cur_el = None
    renderer._xfade_pos = 0
    renderer._xfade_len = 0
    return renderer


def test_renderer_output_shape():
    """process_block must return (2, block_size)."""
    block_size = 480
    renderer = _make_mock_renderer(block_size=block_size)
    x = np.random.randn(block_size).astype(np.float32)
    y = renderer.process_block(x, azimuth=0.0, elevation=0.0)
    assert y.shape == (2, block_size), f"Expected (2, {block_size}), got {y.shape}"
    print("PASS  test_renderer_output_shape")


def test_renderer_continuous_stream():
    """Stream many blocks without exceptions and verify output shape each time."""
    block_size = 480
    renderer = _make_mock_renderer(block_size=block_size)
    rng = np.random.default_rng(0)
    for i in range(50):
        x = rng.standard_normal(block_size).astype(np.float32)
        az = (i * 7.3) % 360.0
        y = renderer.process_block(x, azimuth=az, elevation=0.0)
        assert y.shape == (2, block_size), f"Block {i}: wrong shape {y.shape}"
    print("PASS  test_renderer_continuous_stream")


def test_renderer_crossfade_no_nan():
    """During a crossfade, output must contain no NaN or Inf values."""
    block_size = 480
    renderer = _make_mock_renderer(block_size=block_size, crossfade_ms=20.0)
    x = np.ones(block_size, dtype=np.float32) * 0.5

    # Force many IR switches (large azimuth jumps each block)
    azimuths = np.linspace(0, 360, 40, endpoint=False)
    for az in azimuths:
        y = renderer.process_block(x, azimuth=float(az), elevation=0.0)
        assert not np.any(np.isnan(y)), "NaN in output during crossfade"
        assert not np.any(np.isinf(y)), "Inf in output during crossfade"
    print("PASS  test_renderer_crossfade_no_nan")


def test_renderer_wrong_block_size_raises():
    """Feeding a block of the wrong size must raise ValueError."""
    renderer = _make_mock_renderer(block_size=480)
    try:
        renderer.process_block(np.ones(256, dtype=np.float32))
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("PASS  test_renderer_wrong_block_size_raises")


def test_renderer_ir_length_switch():
    """Switching between IRs of different lengths (HRIR→BRIR) must not crash."""
    block_size = 480

    renderer = _make_mock_renderer(block_size=block_size, crossfade_ms=20.0)

    ir_short = np.zeros(256, dtype=np.float32); ir_short[0] = 0.5
    ir_long  = np.zeros(14400, dtype=np.float32); ir_long[0] = 0.5

    ir_toggle = [False]

    def alternating_get_ir_cached(az, el):
        ir_toggle[0] = not ir_toggle[0]
        ir = ir_long if ir_toggle[0] else ir_short
        return ir.copy(), ir.copy()

    renderer._provider.get_ir_cached = alternating_get_ir_cached

    x = np.ones(block_size, dtype=np.float32) * 0.1
    for i in range(30):
        az = float((i * 45) % 360)
        y = renderer.process_block(x, azimuth=az, elevation=0.0)
        assert y.shape == (2, block_size)
        assert not np.any(np.isnan(y)), f"NaN on block {i}"
    print("PASS  test_renderer_ir_length_switch")


def test_renderer_cache_miss_first_call_returns_silence():
    """
    If no IR is preloaded at all, the first process_block call must return
    silence (zeros) — never block or raise an exception.
    """
    block_size = 480
    renderer = _make_mock_renderer(block_size=block_size)
    # Restrict the cache to an empty set → every angle is a cache miss
    renderer._provider.set_cached_angles(set())

    x = np.ones(block_size, dtype=np.float32) * 0.5
    y = renderer.process_block(x, azimuth=0.0, elevation=0.0)
    assert y.shape == (2, block_size), f"Wrong shape on silence: {y.shape}"
    np.testing.assert_array_equal(y, 0.0, err_msg="Expected silence on cache miss")
    print("PASS  test_renderer_cache_miss_first_call_returns_silence")


def test_renderer_cache_miss_keeps_current_ir():
    """
    When the position changes but the new IR is not cached, the renderer must
    keep using the current IR (no switch, no exception, no blocking).
    """
    block_size = 480
    renderer = _make_mock_renderer(block_size=block_size)

    # Pre-populate: only az=0 is "cached"
    renderer._provider.set_cached_angles({(0.0, 0.0)})

    x = np.ones(block_size, dtype=np.float32) * 0.5

    # First block: az=0 is cached → initialises convolvers normally
    y0 = renderer.process_block(x, azimuth=0.0, elevation=0.0)
    assert y0.shape == (2, block_size)
    assert not np.all(y0 == 0.0), "Expected non-silence after cache hit"

    saved_az = renderer._cur_az
    saved_el = renderer._cur_el

    # Second block: az=90 is NOT cached → must keep current IR
    y1 = renderer.process_block(x, azimuth=90.0, elevation=0.0)
    assert y1.shape == (2, block_size)
    assert renderer._cur_az == saved_az, "Current az must not change on cache miss"
    assert renderer._cur_el == saved_el, "Current el must not change on cache miss"
    assert renderer._xfade_len == 0, "No crossfade must be started on cache miss"
    print("PASS  test_renderer_cache_miss_keeps_current_ir")


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    tests = [
        test_olsconv_output_shape,
        test_olsconv_wrong_block_raises,
        test_olsconv_delta_ir_passthrough,
        test_olsconv_streaming_continuity,
        test_olsconv_reset_clears_state,
        test_olsconv_long_ir,
        test_renderer_output_shape,
        test_renderer_continuous_stream,
        test_renderer_crossfade_no_nan,
        test_renderer_wrong_block_size_raises,
        test_renderer_ir_length_switch,
        test_renderer_cache_miss_first_call_returns_silence,
        test_renderer_cache_miss_keeps_current_ir,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as exc:
            print(f"FAIL  {t.__name__}: {exc}")
            failed += 1
    print(f"\n{'All tests passed.' if not failed else f'{failed} test(s) failed.'}")
    sys.exit(failed)
