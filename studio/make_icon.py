"""Writes studio/icon.ico (the app's purple-to-pink gem mark) without any image library."""
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
A, B = (0x7C, 0x5C, 0xFF), (0xFF, 0x5E, 0xA8)
GEMS = [((0.36, 0.40), 0.13, (0x35, 0xD4, 0x6F)), ((0.64, 0.40), 0.13, (0xFF, 0x4F, 0x63)),
        ((0.50, 0.66), 0.13, (0xFF, 0xD4, 0x3B))]


def pixel(x, y):
    """Colour (r, g, b, a) at x, y in 0..1."""
    r = 0.22
    dx, dy = max(r - x, 0, x - (1 - r)), max(r - y, 0, y - (1 - r))
    if dx * dx + dy * dy > r * r:
        return (0, 0, 0, 0)
    for (cx, cy), cr, col in GEMS:
        d = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
        if d < cr:
            return (*col, 255) if d < cr * 0.62 else (255, 255, 255, 255)
    t = (x + y) / 2
    return tuple(round(A[i] + (B[i] - A[i]) * t) for i in range(3)) + (255,)


def image(size, ss=4):
    rows = []
    for py in range(size):
        row = []
        for px in range(size):
            acc = [0, 0, 0, 0]
            for sy in range(ss):
                for sx in range(ss):
                    r, g, b, a = pixel((px + (sx + 0.5) / ss) / size, (py + (sy + 0.5) / ss) / size)
                    acc = [acc[0] + r * a, acc[1] + g * a, acc[2] + b * a, acc[3] + a]
            a = acc[3] / (ss * ss)
            row.append((0, 0, 0, 0) if not acc[3] else
                       (round(acc[0] / acc[3]), round(acc[1] / acc[3]), round(acc[2] / acc[3]), round(a)))
        rows.append(row)
    # 32-bit DIB: bottom-up BGRA rows, then a 1-bit AND mask (all zero, alpha does the work)
    pixels = b"".join(bytes((b, g, r, a)) for row in reversed(rows) for (r, g, b, a) in row)
    mask = bytes(((size + 31) // 32) * 4 * size)
    header = struct.pack("<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0, len(pixels) + len(mask), 0, 0, 0, 0)
    return header + pixels + mask


def main():
    sizes = [16, 24, 32, 48, 64, 128]
    blobs = [image(s) for s in sizes]
    out = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    for s, blob in zip(sizes, blobs):
        out += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(blob), offset)
        offset += len(blob)
    with open(os.path.join(HERE, "icon.ico"), "wb") as fh:
        fh.write(out + b"".join(blobs))


if __name__ == "__main__":
    main()
