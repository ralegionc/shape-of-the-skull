"""16x16 pictures of the letters A to J, drawn with the fonts that ship with matplotlib.
Each one is tilted, moved, resized and speckled at random, so no download is needed."""
import os
import numpy as np
import matplotlib
from PIL import Image, ImageDraw, ImageFont

FONTS = ["DejaVuSans", "DejaVuSans-Bold", "DejaVuSans-Oblique", "DejaVuSansMono", "DejaVuSansMono-Bold", "DejaVuSerif",
         "DejaVuSerif-Bold", "DejaVuSerif-Italic", "STIXGeneral", "STIXGeneralBol", "STIXGeneralItalic", "cmr10", "cmb10", "cmss10", "cmtt10"]


def draw(letter, font, rng):
    im = Image.new("L", (64, 64))
    f = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", font + ".ttf"), int(rng.integers(40, 56)))
    x = 32 + rng.uniform(-3, 3), 32 + rng.uniform(-3, 3)
    ImageDraw.Draw(im).text(x, "ABCDEFGHIJ"[letter], fill=255, font=f, anchor="mm")
    im = im.rotate(rng.uniform(-10, 10), Image.BILINEAR).resize((16, 16), Image.BOX)
    return np.asarray(im, np.float32).ravel() / 255


def letters(n=6400, n_test=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    X = np.stack([draw(a, FONTS[rng.integers(len(FONTS))], rng) for a in y])
    X = (X + rng.normal(0, 0.1, X.shape) - 0.3).astype(np.float32)
    return X[n_test:], y[n_test:], X[:n_test], y[:n_test]
