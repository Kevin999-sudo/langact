"""Generate a simple architecture diagram for README and reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def box(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], text: str, fill: tuple[int, int, int]) -> None:
    draw.rounded_rectangle(xy, radius=14, fill=fill, outline=(220, 224, 230), width=2)
    x0, y0, x1, y1 = xy
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    lines = text.splitlines()
    line_font = font(18)
    total_height = len(lines) * 24
    y = cy - total_height // 2
    for line in lines:
        width = draw.textlength(line, font=line_font)
        draw.text((cx - width / 2, y), line, fill=(255, 255, 255), font=line_font)
        y += 24


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int]) -> None:
    draw.line([start, end], fill=(170, 180, 195), width=4)
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = max(1.0, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / length, dy / length
    left_x = end[0] - 12 * ux - 7 * uy
    left_y = end[1] - 12 * uy + 7 * ux
    right_x = end[0] - 12 * ux + 7 * uy
    right_y = end[1] - 12 * uy - 7 * ux
    draw.polygon([end, (left_x, left_y), (right_x, right_y)], fill=(170, 180, 195))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "architecture.png")
    args = parser.parse_args()

    image = Image.new("RGB", (1120, 620), (24, 28, 34))
    draw = ImageDraw.Draw(image)

    draw.text((28, 20), "LangAct Local architecture", fill=(245, 247, 250), font=font(30))
    draw.text((28, 58), "State-only language-conditioned manipulation on MuJoCo Fetch, CPU-only and locally reproducible", fill=(180, 190, 205), font=font(17))

    box(draw, (40, 110, 230, 190), "Instruction\nEnglish template", (54, 88, 130))
    box(draw, (270, 110, 460, 190), "BoW encoder\nknown tokens only", (46, 102, 108))
    box(draw, (500, 110, 700, 190), "Compositional parser\ndepth + horizontal", (94, 74, 132))
    box(draw, (740, 110, 940, 190), "Relation goal grid\n8 discrete targets", (118, 82, 58))

    box(draw, (40, 250, 230, 330), "Goal mask\nno desired_goal", (132, 58, 72))
    box(draw, (270, 250, 460, 330), "Policy input\nstate + goal + prev", (54, 88, 130))
    box(draw, (500, 250, 700, 330), "Gaussian policy\nMLP / ACT-style", (46, 102, 108))
    box(draw, (740, 250, 940, 330), "MuJoCo Fetch\nReach / Push / PickPlace", (94, 74, 132))

    box(draw, (40, 400, 330, 480), "Evidence\nfresh seeds + paired CI", (118, 82, 58))
    box(draw, (370, 400, 660, 480), "Post-training\nBC / DAgger / RFT", (54, 88, 130))
    box(draw, (700, 400, 1000, 480), "Deployment\nONNX / INT8 / OpenVINO", (46, 102, 108))

    arrow(draw, (230, 150), (270, 150))
    arrow(draw, (460, 150), (500, 150))
    arrow(draw, (700, 150), (740, 150))

    arrow(draw, (135, 190), (135, 250))
    arrow(draw, (230, 290), (270, 290))
    arrow(draw, (460, 290), (500, 290))
    arrow(draw, (700, 290), (740, 290))

    arrow(draw, (185, 330), (185, 400))
    arrow(draw, (515, 330), (515, 400))
    arrow(draw, (850, 330), (850, 400))

    draw.text((40, 515), "Interview hooks: no-goal collapse, held-out composition, DAgger/RFT negative results, INT8 regression, NPU slower than CPU.", fill=(190, 200, 215), font=font(18))
    draw.text((40, 545), "Boundaries: simulation only, no pixels, no VLA, no real robot, no ROS2 integration yet.", fill=(150, 165, 185), font=font(18))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
