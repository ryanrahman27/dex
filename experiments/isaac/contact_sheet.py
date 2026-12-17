"""Show the first survey and last approach images for each independent trial."""

import argparse
from pathlib import Path

from edit import font
from PIL import Image, ImageDraw
from verify import FRESH_CASES

from taku_live.console_score import grade, load_take


def sheet(root, out):
    im = Image.new("RGB", (1120, 112 + len(FRESH_CASES) * 176), (10, 18, 23))
    d = ImageDraw.Draw(im)
    paper = (241, 239, 232)
    accent = (140, 228, 218)
    amber = (255, 160, 85)
    d.text((28, 33), "TAKU  /  RGB", font=font(21, "mono"), fill=accent)
    for i, title in enumerate(["SURVEY", "PLUG", "FADER", "DIAL", "KEY"]):
        d.text((230 + 176 * i, 33), title, font=font(20, "mono"), fill=paper)
    for row, (seed, style, _, _) in enumerate(FRESH_CASES):
        path = root / str(seed)
        episode = load_take(path)
        if episode["style"] != style or episode["seed"] != seed:
            raise ValueError("Unexpected case")
        y = 86 + row * 176
        passed = grade(episode)["passed"]
        d.text((28, y + 21), style.title(), font=font(28, "display"), fill=paper)
        d.text((28, y + 63), f"SEED {seed}", font=font(19, "mono"), fill=paper)
        d.text(
            (28, y + 107),
            "PASS" if passed else "MISS",
            font=font(20, "mono"),
            fill=accent if passed else amber,
        )
        frames = episode["frames"]
        images = [frames[0]["rgb"]]
        for task in ("patch", "level", "dial", "key"):
            obs = [
                f["rgb"]
                for f in frames
                if f["task"] == task and f["skill"] == "reach" and "hand" in f["rgb"]
            ]
            images.append(obs[-1] if obs else None)
        for i, name in enumerate(images):
            x = 230 + 176 * i
            if name is None:
                d.text((x, y + 67), "NO VIEW", font=font(16, "mono"), fill=amber)
                continue
            if Path(name).name != name:
                raise ValueError("Invalid frame")
            with Image.open(path / "rgb" / name) as img:
                if img.size != (160, 160):
                    raise ValueError("Unexpected size")
                im.paste(img, (x, y))
    im.save(out, quality=96, subsampling=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sheet(args.input, args.out)
