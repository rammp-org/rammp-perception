"""sensor_msgs/CompressedImage and Image straight from its serialized bytes (CDR, as `raw=True` subscriptions and bag
files hand them over). rclpy turns every message it receives into Python objects while holding the GIL; at
30 fps from six cameras that starves the processing threads, though only a few frames a second are used.
With raw messages, a callback reads just the stamp; the JPEG is sliced out only for the frames processed.
"""

import struct


def _align(off, n):
    """CDR aligns to the start of the body, after the 4-byte encapsulation header."""
    return off + (-(off - 4) % n)


def _endian(buf):
    return "<" if buf[1] & 1 else ">"  # encapsulation 0x0001 = little-endian CDR


def stamp(buf):
    """(sec, nanosec) of the header."""
    return struct.unpack_from(_endian(buf) + "iI", buf, 4)


def compressed_image(buf):
    """-> (sec, nanosec, frame_id, format, data memoryview) without copying the image bytes."""
    e = _endian(buf)
    sec, nsec = struct.unpack_from(e + "iI", buf, 4)
    off = 12
    strings = []
    for _ in range(2):  # header.frame_id, format
        off = _align(off, 4)
        (n,) = struct.unpack_from(e + "I", buf, off)
        strings.append(
            bytes(buf[off + 4 : off + 4 + n - 1]).decode()
        )  # n counts the trailing NUL
        off += 4 + n
    off = _align(off, 4)
    (n,) = struct.unpack_from(e + "I", buf, off)
    return sec, nsec, strings[0], strings[1], memoryview(buf)[off + 4 : off + 4 + n]


def image(buf):
    """sensor_msgs/Image -> (sec, nanosec, frame_id, height, width, encoding, step, data memoryview)."""
    e = _endian(buf)
    sec, nsec = struct.unpack_from(e + "iI", buf, 4)
    off = 12
    (n,) = struct.unpack_from(e + "I", buf, off)
    frame_id = bytes(buf[off + 4 : off + 4 + n - 1]).decode()
    off = _align(off + 4 + n, 4)
    height, width = struct.unpack_from(e + "II", buf, off)
    off += 8
    (n,) = struct.unpack_from(e + "I", buf, off)
    encoding = bytes(buf[off + 4 : off + 4 + n - 1]).decode()
    off += 4 + n + 1  # the string, then is_bigendian (uint8)
    off = _align(off, 4)
    (step,) = struct.unpack_from(e + "I", buf, off)
    off += 4
    (n,) = struct.unpack_from(e + "I", buf, off)
    return (
        sec,
        nsec,
        frame_id,
        height,
        width,
        encoding,
        step,
        memoryview(buf)[off + 4 : off + 4 + n],
    )
