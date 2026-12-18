"""Generate multi-resolution Windows ICO icon (assets/hakz_tool.ico) using stdlib zlib+struct."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path


def _encode_rgba_png(width: int, height: int, pixels: bytes) -> bytes:
    """Encode raw RGBA pixels (row-major) as a valid PNG byte stream."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    stride = width * 4
    for y in range(height):
        raw_rows.append(0)  # Filter type 0 (None)
        raw_rows.extend(pixels[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _render_icon_rgba(size: int) -> bytes:
    """Draw a rounded dark-navy badge with cyan accent ring and crisp white/cyan 'H' mark."""
    buf = bytearray(size * size * 4)
    cx = (size - 1) / 2.0
    cy = (size - 1) / 2.0
    r_outer = size * 0.46
    r_ring = size * 0.40
    r_inner = size * 0.35

    for y in range(size):
        for x in range(size):
            # Rounded-square SDF distance
            dx = abs(x - cx)
            dy = abs(y - cy)
            corner = size * 0.22
            q_x = max(0.0, dx - (r_outer - corner))
            q_y = max(0.0, dy - (r_outer - corner))
            dist = (q_x * q_x + q_y * q_y) ** 0.5 + min(max(dx - (r_outer - corner), dy - (r_outer - corner)), 0.0) - corner

            idx = (y * size + x) * 4
            if dist > 0.5:
                continue  # transparent

            # Base dark navy gradient
            t = y / max(1, size - 1)
            r = int(13 + t * 8)
            g = int(24 + t * 14)
            b = int(46 + t * 24)
            a = 255 if dist <= -0.5 else max(0, min(255, int((0.5 - dist) * 255)))

            # Subtle cyan accent border near edge
            if -max(1.5, size * 0.06) <= dist <= 0.0:
                r, g, b = 34, 211, 238  # Cyan #22d3ee

            # Crisp stylized 'H' + play triangle accent in center
            nx = (x - cx) / max(1.0, size * 0.5)
            ny = (y - cy) / max(1.0, size * 0.5)
            left_bar = -0.42 <= nx <= -0.18 and -0.48 <= ny <= 0.48
            right_bar = 0.18 <= nx <= 0.42 and -0.48 <= ny <= 0.48
            cross_bar = -0.42 <= nx <= 0.42 and -0.11 <= ny <= 0.11
            if left_bar or right_bar:
                r, g, b = 241, 245, 249  # Crisp off-white
            elif cross_bar:
                r, g, b = 56, 189, 248   # Bright sky cyan accent

            buf[idx : idx + 4] = bytes((r, g, b, a))
    return bytes(buf)


def build_ico(output_path: Path) -> Path:
    sizes = (16, 32, 48, 64, 256)
    images = [_encode_rgba_png(s, s, _render_icon_rgba(s)) for s in sizes]

    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = bytearray()
    for sz, png_bytes in zip(sizes, images):
        dim_byte = 0 if sz >= 256 else sz
        entries.extend(
            struct.pack(
                "<BBBBHHII",
                dim_byte,
                dim_byte,
                0,
                0,
                1,
                32,
                len(png_bytes),
                offset,
            )
        )
        offset += len(png_bytes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(header + bytes(entries) + b"".join(images))
    return output_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "assets" / "hakz_tool.ico"
    build_ico(out)
    print(f"Generated icon: {out} ({out.stat().st_size} bytes)")
