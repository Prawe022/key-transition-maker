from pathlib import Path

from PIL import Image, ImageDraw


def make_icon() -> None:
    size = 256
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    mask = Image.new("L", (size, size), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle((8, 8, 248, 248), radius=54, fill=255)

    gradient = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pixels = gradient.load()
    for y in range(size):
        t = y / (size - 1)
        r = round(2 + 5 * t)
        g = round(132 - 43 * t)
        b = round(199 - 32 * t)
        for x in range(size):
            pixels[x, y] = (r, g, b, 255)
    image.alpha_composite(Image.composite(gradient, Image.new("RGBA", image.size), mask))

    draw = ImageDraw.Draw(image)
    # Minimal landscape silhouette.
    draw.polygon(
        [(18, 180), (62, 145), (94, 168), (137, 123), (172, 160), (238, 132), (238, 226), (18, 226)],
        fill=(7, 38, 62, 255),
    )
    # Mouse-selection hint, using rounded corner marks instead of small text.
    cyan = (224, 247, 255, 255)
    width = 10
    x1, y1, x2, y2, arm = 48, 43, 208, 142, 27
    for points in (
        [(x1, y1 + arm), (x1, y1), (x1 + arm, y1)],
        [(x2 - arm, y1), (x2, y1), (x2, y1 + arm)],
        [(x1, y2 - arm), (x1, y2), (x1 + arm, y2)],
        [(x2 - arm, y2), (x2, y2), (x2, y2 - arm)],
    ):
        draw.line(points, fill=cyan, width=width, joint="curve")

    output = Path(__file__).resolve().parents[1] / "assets"
    output.mkdir(parents=True, exist_ok=True)
    image.save(output / "app.png")
    image.save(
        output / "app.ico",
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )


if __name__ == "__main__":
    make_icon()
