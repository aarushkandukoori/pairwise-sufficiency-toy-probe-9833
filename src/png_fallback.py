"""Standard-library PNG line chart, used only when matplotlib is missing.

Part of a toy illustration on synthetic data. It draws a black and white line
chart with a tiny 3x5 pixel font (upper case only), so the demo can always
write results/figure.png without extra packages.
"""
import math
import struct
import zlib

_FONT = {
    "0": "111/101/101/101/111", "1": "010/110/010/010/111", "2": "111/001/111/100/111",
    "3": "111/001/111/001/111", "4": "101/101/111/001/001", "5": "111/100/111/001/111",
    "6": "111/100/111/101/111", "7": "111/001/001/001/001", "8": "111/101/111/101/111",
    "9": "111/101/111/001/111", "A": "010/101/111/101/101", "B": "110/101/110/101/110",
    "C": "011/100/100/100/011", "D": "110/101/101/101/110", "E": "111/100/110/100/111",
    "F": "111/100/110/100/100", "G": "011/100/101/101/011", "H": "101/101/111/101/101",
    "I": "111/010/010/010/111", "J": "001/001/001/101/010", "K": "101/101/110/101/101",
    "L": "100/100/100/100/111", "M": "101/111/111/101/101", "N": "110/101/101/101/101",
    "O": "010/101/101/101/010", "P": "110/101/110/100/100", "Q": "010/101/101/110/011",
    "R": "110/101/110/101/101", "S": "011/100/010/001/110", "T": "111/010/010/010/010",
    "U": "101/101/101/101/111", "V": "101/101/101/101/010", "W": "101/101/111/111/101",
    "X": "101/101/010/101/101", "Y": "101/101/010/010/010", "Z": "111/001/010/100/111",
    ".": "000/000/000/000/010", "-": "000/000/111/000/000", "(": "001/010/010/010/001",
    ")": "100/010/010/010/100", ",": "000/000/000/010/100", "=": "000/111/000/111/000",
    ":": "000/010/000/010/000", "@": "111/101/111/100/011", "/": "001/001/010/100/100",
    "+": "000/010/111/010/000",
}


def _bits(ch):
    """(row, col) pairs of lit pixels for one character."""
    rows = _FONT.get(ch.upper(), "000/000/000/000/000").split("/")
    return [(r, c) for r in range(5) for c in range(3) if rows[r][c] == "1"]


def text_width(s, scale=2):
    """Pixel width of a string in the tiny font."""
    return len(s) * 4 * scale - scale


def _dash_on(pos, dash):
    """True if arc length pos falls in an 'on' part of the dash pattern."""
    if not dash:
        return True
    pos = pos % sum(dash)
    for i, d in enumerate(dash):
        if pos < d:
            return i % 2 == 0
        pos -= d
    return True


class Canvas:
    """8-bit grayscale pixel buffer with a few drawing helpers."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def set(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def block(self, x, y, size, v=0):
        for dy in range(size):
            for dx in range(size):
                self.set(x + dx, y + dy, v)

    def line(self, x0, y0, x1, y1, width=1, dash=None, v=0):
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        step = math.hypot(x1 - x0, y1 - y0) / n
        off = width // 2
        for i in range(n + 1):
            if not _dash_on(i * step, dash):
                continue
            x = int(round(x0 + (x1 - x0) * i / n))
            y = int(round(y0 + (y1 - y0) * i / n))
            self.block(x - off, y - off, width, v)

    def text(self, x, y, s, scale=2, v=0):
        for i, ch in enumerate(s):
            for r, c in _bits(ch):
                self.block(x + i * 4 * scale + c * scale, y + r * scale, scale, v)

    def vtext(self, x, y, s, scale=2, v=0):
        """Text rotated 90 degrees, read upwards starting at (x, y)."""
        for i, ch in enumerate(s):
            base = y - i * 4 * scale
            for r, c in _bits(ch):
                self.block(x + r * scale, base - (c + 1) * scale + 1, scale, v)

    def marker(self, x, y, kind, r=5, v=0):
        if kind == "square":
            self.block(x - r + 1, y - r + 1, 2 * r - 1, v)
        elif kind == "diamond":
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if abs(dx) + abs(dy) <= r:
                        self.set(x + dx, y + dy, v)
        elif kind == "circle":
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    d = math.hypot(dx, dy)
                    if d <= r:
                        self.set(x + dx, y + dy, v if d >= r - 1.6 else 255)
        else:
            self.line(x - r, y - r, x + r, y + r, 2, None, v)
            self.line(x - r, y + r, x + r, y - r, 2, None, v)

    def save(self, path):
        """Write a grayscale PNG using zlib and struct only."""
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                        for y in range(self.h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        head = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
                    + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def line_chart(path, xs, series, title, xlabel, ylabel, w=900, h=600):
    """Draw series = [(label, ys, dash, marker), ...] against xs and save."""
    cv = Canvas(w, h)
    left, right, top, bottom = 90, 640, 60, 520
    ymax = max(max(ys) for _, ys, _, _ in series)
    ymax = max(0.1, math.ceil(ymax * 10 + 0.5) / 10)
    x0, x1 = min(xs), max(xs)

    def px(x):
        return int(round(left + (x - x0) / (x1 - x0) * (right - left)))

    def py(y):
        return int(round(bottom - y / ymax * (bottom - top)))

    for i in range(int(round(ymax * 10)) + 1):
        yv = i / 10
        yy = py(yv)
        for xg in range(left, right, 4):
            cv.set(xg, yy, 200)
        cv.line(left - 6, yy, left, yy)
        lab = "%.1f" % yv
        cv.text(left - 12 - text_width(lab), yy - 5, lab)
    for i, xv in enumerate(xs):
        if i % 2:
            continue
        xx = px(xv)
        cv.line(xx, bottom, xx, bottom + 6)
        lab = "%.1f" % xv
        cv.text(xx - text_width(lab) // 2, bottom + 12, lab)
    for a, b, c, d in ((left, top, right, top), (left, bottom, right, bottom),
                       (left, top, left, bottom), (right, top, right, bottom)):
        cv.line(a, b, c, d)

    for label, ys, dash, mk in series:
        pts = [(px(x), py(y)) for x, y in zip(xs, ys)]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            cv.line(ax, ay, bx, by, 2, dash)
        for ax, ay in pts:
            cv.marker(ax, ay, mk)

    for i, (label, _, dash, mk) in enumerate(series):
        ly = top + 12 + i * 30
        cv.line(658, ly, 698, ly, 2, dash)
        cv.marker(678, ly, mk)
        cv.text(708, ly - 5, label)

    cv.text((w - text_width(title)) // 2, 22, title)
    cv.text((left + right - text_width(xlabel)) // 2, bottom + 40, xlabel)
    cv.vtext(28, (top + bottom + text_width(ylabel)) // 2, ylabel)
    cv.save(path)
