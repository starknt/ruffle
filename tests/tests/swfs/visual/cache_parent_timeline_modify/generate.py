"""Generate four authored frames and their independent, pixel-aligned reference images."""
from pathlib import Path
from struct import pack

from PIL import Image, ImageDraw


def bits(*fields):
    text = "".join(f"{value & ((1 << width) - 1):0{width}b}" for value, width in fields)
    text += "0" * (-len(text) % 8)
    return bytes(int(text[i:i + 8], 2) for i in range(0, len(text), 8))


def rect(width, height):
    return bits((12, 5), (0, 12), (20 * width, 12), (0, 12), (20 * height, 12))


def translate(x, y):
    return bits((0, 1), (0, 1), (12, 5), (20 * x, 12), (20 * y, 12))


def tag(code, data=b""):
    return pack("<HI", (code << 6) | 63, len(data)) + data


def edge(vertical, twips):
    return ((1, 1), (1, 1), (7, 4), (0, 1), (vertical, 1), (twips, 9))


def square():
    # DefineShape3, one opaque red fill. FillStyle1 = 1, four straight edges.
    edges = bits((1, 4), (0, 4), (0, 1), (4, 5), (1, 1),
                 *edge(0, 160), *edge(1, 160), *edge(0, -160), *edge(1, -160), (0, 6))
    return tag(32, pack("<H", 1) + rect(8, 8) + bytes([1, 0, 255, 0, 0, 255, 0]) + edges)


def child(x, green, first=False):
    # PlaceObject2, then Modify with a matrix and an RGBA transform on each frame.
    data = pack("<BH", 0x0e if first else 0x0d, 1)
    if first:
        data += pack("<H", 1)
    color = (bits((1, 1), (0, 1), (9, 4), (-255, 9), (255, 9), (0, 9), (0, 9))
             if green else bits((0, 1), (0, 1), (0, 4)))
    return tag(26, data + translate(x, 0) + color)


def make_movie():
    show = tag(1)
    frames = [child(0, False, True), child(0, False), child(12, True), child(12, True)]
    sprite = tag(39, pack("<HH", 2, 4) + b"".join(frame + show for frame in frames) + tag(0))
    # PlaceObject3 puts the parent at (4,4), with cacheAsBitmap enabled.
    parent = tag(70, pack("<BBHH", 0x06, 0x04, 1, 2) + translate(4, 4) + b"\x01")
    body = (rect(40, 24) + pack("<HH", 60 << 8, 1) + tag(69, pack("<I", 0))
            + tag(9, b"\x00\x00\x00") + square() + sprite + parent + show + tag(0))
    return b"FWS\x0b" + pack("<I", len(body) + 8) + body


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    (folder / "test.swf").write_bytes(make_movie())
    for name, x, color in [("initial", 4, "red"), ("unchanged", 4, "red"),
                           ("moved", 16, "#00ff00"), ("unchanged_moved", 16, "#00ff00")]:
        image = Image.new("RGBA", (40, 24), "black")
        ImageDraw.Draw(image).rectangle((x, 4, x + 7, 11), fill=color)
        image.save(folder / f"{name}.expected.png")
