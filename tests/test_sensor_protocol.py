import numpy as np

from surgintent.hardware import encode_frame, parse_frames


def test_roundtrip_multiple_frames():
    w = [np.array([1.5, -2.0, 0.25, 0.01, -0.02, 0.003], np.float32), np.arange(6, dtype=np.float32)]
    buf = bytearray(encode_frame(w[0]) + encode_frame(w[1]))
    out = parse_frames(buf)
    assert len(out) == 2 and len(buf) == 0
    for a, b in zip(out, w):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_resync_after_garbage_and_false_header():
    good = encode_frame([1, 2, 3, 4, 5, 6])
    buf = bytearray(b"\x00\x11\x48\xAA\x99" + good)  # junk + a fake header
    out = parse_frames(buf)
    assert len(out) == 1
    np.testing.assert_allclose(out[0], [1, 2, 3, 4, 5, 6])


def test_partial_frame_is_kept_for_next_read():
    f = encode_frame([0.5] * 6)
    buf = bytearray(f[:10])
    assert parse_frames(buf) == [] and len(buf) == 10
    buf.extend(f[10:])
    assert len(parse_frames(buf)) == 1


def test_matches_reference_byte_reversal_decoder():
    """Vendor reference decoder: reverse 4 bytes and unpack big-endian ('!f')."""
    import struct

    f = encode_frame([3.14159, -1, 0, 0, 0, 0])
    ref = struct.unpack("!f", bytes([f[5], f[4], f[3], f[2]]))[0]
    assert abs(ref - parse_frames(bytearray(f))[0][0]) < 1e-6
