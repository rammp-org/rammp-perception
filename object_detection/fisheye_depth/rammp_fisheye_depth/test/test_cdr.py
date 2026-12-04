import struct

from rammp_fisheye_depth import cdr


def _string(s, off):
    b = s.encode() + b"\0"
    pad = -(off - 4) % 4
    return b"\0" * pad + struct.pack("<I", len(b)) + b, off + pad + 4 + len(b)


def test_compressed_image_round_trip():
    buf = b"\x00\x01\x00\x00" + struct.pack("<iI", 1764851234, 123456789)
    for s in ("fisheye_front_left_optical_frame", "jpeg"):
        part, _ = _string(s, len(buf))
        buf += part
    data = bytes(range(7)) * 3
    buf += b"\0" * (-(len(buf) - 4) % 4) + struct.pack("<I", len(data)) + data
    assert cdr.stamp(buf) == (1764851234, 123456789)
    sec, nsec, frame, fmt, img = cdr.compressed_image(buf)
    assert (sec, nsec, frame, fmt) == (
        1764851234,
        123456789,
        "fisheye_front_left_optical_frame",
        "jpeg",
    )
    assert bytes(img) == data
