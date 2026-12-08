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
        r = round(91 + 20 * t)
        g = round(33 + 3 * t)
        b = round(182 - 38 * t)
        for x in range(size):
            pixels[x, y] = (r, g, b, 255)
    image.alpha_composite(Image.composite(gradient, Image.new("RGBA", image.size), mask))

    draw = ImageDraw.Draw(image)
    # A narrow skyline-toothed key, matching the generated transition.
    gold = (254, 240, 138, 255)
    shadow = (49, 20, 92, 255)
    draw.polygon(
        [
            (31, 111),
            (126, 111),
            (126, 92),
            (172, 92),
            (172, 164),
            (126, 164),
            (126, 143),
            (111, 143),
            (111, 155),
            (94, 155),
            (94, 137),
            (77, 137),
            (77, 151),
            (58, 151),
            (58, 136),
            (31, 126),
        ],
        fill=shadow,
    )
    draw.polygon(
        [
            (26, 101),
            (132, 101),
            (142, 82),
            (196, 82),
            (228, 128),
            (196, 174),
            (142, 174),
            (132, 153),
            (114, 153),
            (114, 139),
            (98, 139),
            (98, 157),
            (80, 157),
            (80, 142),
            (62, 142),
            (62, 154),
            (43, 154),
            (43, 137),
            (26, 126),
        ],
        fill=gold,
    )
    draw.ellipse((170, 107, 204, 141), fill=(91, 33, 182, 255))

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
