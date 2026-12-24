"""Reader for Clone Hero .sng song packages (one file holding the chart, audio and art).

Layout: "SNGPKG", uint32 version, 16-byte XOR mask; metadata (uint64 length, uint64 count, then
int32-length key/value strings); file index (uint64 length, uint64 count, then byte-length name,
uint64 size, uint64 offset); file data, each file masked with mask[i % 16] ^ (i & 0xFF).
"""

import struct


def _u32(b, o):
    return struct.unpack_from("<I", b, o)[0], o + 4


def _u64(b, o):
    return struct.unpack_from("<Q", b, o)[0], o + 8


class Sng:
    def __init__(self, path):
        with open(path, "rb") as fh:
            self.data = fh.read()
        b = self.data
        if b[:6] != b"SNGPKG":
            raise ValueError("not a .sng file")
        _, o = _u32(b, 6)
        self.mask = b[10:26]
        o = 26
        _, o = _u64(b, o)
        count, o = _u64(b, o)
        self.meta = {}
        for _ in range(count):
            kl, o = _u32(b, o)
            k = b[o:o + kl].decode("utf-8", "replace"); o += kl
            vl, o = _u32(b, o)
            v = b[o:o + vl].decode("utf-8", "replace"); o += vl
            self.meta[k] = v
        _, o = _u64(b, o)
        count, o = _u64(b, o)
        self.files = {}
        for _ in range(count):
            nl = b[o]; o += 1
            name = b[o:o + nl].decode("utf-8", "replace"); o += nl
            size, o = _u64(b, o)
            off, o = _u64(b, o)
            self.files[name] = (off, size)

    def read(self, name):
        off, size = self.files[name]
        raw = self.data[off:off + size]
        # the mask pattern repeats every 256 bytes (16-byte mask, 256-value counter)
        key = bytes(self.mask[i & 15] ^ (i & 0xFF) for i in range(256))
        n = len(raw)
        return _xor_fast(raw, (key * (n // 256 + 1))[:n])


def _xor_fast(a, b):
    import numpy as np
    return (np.frombuffer(a, np.uint8) ^ np.frombuffer(b, np.uint8)).tobytes()


def write(path, meta, files):
    """Write a .sng package. meta: song.ini fields (str -> str); files: list of (name, bytes).
    Section lengths count everything after the length field (the item count included) and file offsets are
    from the start of the file, as in packages made by the official tools. Written to a temporary file first."""
    import os
    mask = os.urandom(16)
    items = [(str(k).encode("utf-8"), str(v).encode("utf-8")) for k, v in meta.items()]
    meta_body = struct.pack("<Q", len(items)) + b"".join(
        struct.pack("<I", len(k)) + k + struct.pack("<I", len(v)) + v for k, v in items)
    names = [n.encode("utf-8") for n, _ in files]
    if any(len(n) > 255 for n in names):
        raise ValueError("file name too long for a .sng")
    index_len = 8 + sum(1 + len(n) + 16 for n in names)
    off = 26 + 8 + len(meta_body) + 8 + index_len + 8
    entries = []
    for n, (_, data) in zip(names, files):
        entries.append(struct.pack("<B", len(n)) + n + struct.pack("<QQ", len(data), off))
        off += len(data)
    index = struct.pack("<Q", len(files)) + b"".join(entries)
    assert len(index) == index_len
    key = bytes(mask[i & 15] ^ (i & 0xFF) for i in range(256))
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(b"SNGPKG" + struct.pack("<I", 1) + mask)
        fh.write(struct.pack("<Q", len(meta_body)) + meta_body)
        fh.write(struct.pack("<Q", len(index)) + index)
        fh.write(struct.pack("<Q", sum(len(d) for _, d in files)))
        for _, data in files:
            fh.write(_xor_fast(data, (key * (len(data) // 256 + 1))[:len(data)]) if data else b"")
    os.replace(tmp, path)
