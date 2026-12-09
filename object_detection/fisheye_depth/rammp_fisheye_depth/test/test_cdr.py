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


def test_image_round_trip():
    # header, height, width, encoding, is_bigendian, step, data: a 3x2 16UC1 depth image
    buf = b"\x00\x01\x00\x00" + struct.pack("<iI", 1796499500, 602571386)
    part, _ = _string("scene_camera_color_optical_frame", len(buf))
    buf += part
    buf += b"\0" * (-(len(buf) - 4) % 4) + struct.pack("<II", 2, 3)
    part, _ = _string("16UC1", len(buf))
    buf += part + b"\0"  # is_bigendian
    data = struct.pack("<6H", 0, 450, 1200, 65535, 7, 3999)
    buf += b"\0" * (-(len(buf) - 4) % 4) + struct.pack("<II", 6, len(data)) + data
    sec, nsec, frame, h, w, enc, step, img = cdr.image(buf)
    assert (sec, nsec, frame, h, w, enc, step) == (
        1796499500,
        602571386,
        "scene_camera_color_optical_frame",
        2,
        3,
        "16UC1",
        6,
    )
    assert bytes(img) == data
