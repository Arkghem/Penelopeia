"""Reference images for the renderer's decoder test (penelopeia_decoder_test, ctest `decoder`).

    python3 mock/make_decoder_fixtures.py

Writes mock/fixtures/decoder/:

  shapes.rgb       a 64x36 RGB picture, raw bytes: the raw codec's input, and its reference too
  shapes.rgba      the same expanded to RGBA: what the raw codec has to produce
  shapes.jpg       the same encoded the way the bridge encodes frames (JPEG, quality 90)
  shapes.pil.rgb   Pillow's decode of shapes.jpg: the JPEG codec's reference

The fixtures are in git, so the C++ test needs neither Python nor the recording. Pillow and numpy
are needed only to regenerate them (the Mac's Python 3.12 has both).
"""
import numpy as np
from PIL import Image, ImageDraw

from pathlib import Path

WIDTH, HEIGHT = 64, 36


def picture() -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT))
    px = img.load()
    for y in range(HEIGHT):
        for x in range(WIDTH):
            px[x, y] = (x * 255 // (WIDTH - 1), y * 255 // (HEIGHT - 1), (x * 7 + y * 13) % 256)
    draw = ImageDraw.Draw(img)
    draw.ellipse((8, 6, 28, 26), fill=(250, 40, 40))
    draw.rectangle((40, 10, 58, 30), fill=(20, 60, 220))
    draw.line((0, 35, 63, 0), fill=(255, 255, 255), width=2)
    return img


def main() -> None:
    out = Path(__file__).resolve().parent / "fixtures" / "decoder"
    out.mkdir(parents=True, exist_ok=True)

    img = picture()
    rgb = np.asarray(img, dtype=np.uint8)
    rgba = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = 255

    jpg_path = out / "shapes.jpg"
    img.save(jpg_path, "JPEG", quality=90)            # what mock_bridge._encode does
    pil = np.asarray(Image.open(jpg_path).convert("RGB"), dtype=np.uint8)

    (out / "shapes.rgb").write_bytes(rgb.tobytes())
    (out / "shapes.rgba").write_bytes(rgba.tobytes())
    (out / "shapes.pil.rgb").write_bytes(pil.tobytes())
    loss = np.abs(pil.astype(int) - rgb.astype(int))
    print(f"wrote 4 fixtures to {out}; the JPEG differs from the original by at most {loss.max()} "
          f"(mean {loss.mean():.2f}) per channel")


if __name__ == "__main__":
    main()
