"""Build a short GIF preview of the LangAct demo and headline evidence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont


def font(size: int = 18):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def wrap(draw: ImageDraw.ImageDraw, text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=font(18)) <= width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def slide(lines: list[str]) -> Image.Image:
    image = Image.new("RGB", (480, 480), (24, 28, 34))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 480, 58), fill=(38, 84, 140))
    draw.text((18, 18), "LangAct Local", fill=(255, 255, 255), font=font(24))
    y = 92
    for line in lines:
        for wrapped in wrap(draw, line, 430):
            draw.text((18, y), wrapped, fill=(235, 238, 242), font=font(18))
            y += 28
        y += 8
    return image


def load_frames(path: Path, max_frames: int) -> list[Image.Image]:
    if not path.exists():
        return []
    frames = imageio.mimread(str(path))
    if not frames:
        return []
    stride = max(1, len(frames) // max_frames)
    chosen = frames[::stride][:max_frames]
    images = []
    for frame in chosen:
        image = Image.fromarray(frame)
        image.thumbnail((480, 480))
        canvas = Image.new("RGB", (480, 480), (12, 12, 16))
        canvas.paste(image, ((480 - image.width) // 2, (480 - image.height) // 2))
        images.append(canvas)
    return images


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("report/demo_slideshow.gif"))
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--slide-seconds", type=float, default=3.0)
    parser.add_argument("--max-demo-frames", type=int, default=90)
    args = parser.parse_args()

    slides = [
        slide([
            "State-only language-conditioned manipulation on MuJoCo Fetch.",
            "Trained and measured entirely on a laptop CPU.",
            "Every published number is recomputable from committed JSON evidence.",
        ]),
        slide([
            "Pipeline:",
            "English instruction -> compositional parser -> goal vector -> Gaussian policy -> MuJoCo action.",
            "The policy never sees desired_goal or achieved_goal.",
        ]),
        slide([
            "Held-out composition:",
            "back-right is never trained as a pair, although back and right are seen separately.",
            "Parser accuracy is 100% in the 3-seed PickAndPlace grid.",
        ]),
        slide([
            "Main post-training result:",
            "DAgger -> RFT improves PickAndPlace across seeds 0/1/2.",
            "Nominal paired deltas vs BC: +4.5 / +9.6 / +4.1 pp.",
            "Moderate paired deltas vs BC: +28.5 / +38.1 / +8.2 pp.",
        ]),
        slide([
            "Deployment measurements:",
            "ONNX Runtime CPU p50: 0.022-0.034 ms.",
            "INT8 is about 3.5x smaller but not uniformly safer or faster.",
            "OpenVINO CPU/iGPU/NPU are slower than ONNX Runtime CPU at this model size.",
        ]),
        slide([
            "Boundaries:",
            "Simulation only. No real robot, no sim-to-real claim.",
            "State observations only. No pixels, no VLA, no open-vocabulary language model.",
        ]),
    ]

    frames: list[Image.Image] = []
    slide_frames = max(1, int(args.slide_seconds * args.fps))
    for item in slides[:3]:
        frames.extend([item] * slide_frames)

    frames.extend(load_frames(ROOT / "report" / "demo.gif", args.max_demo_frames))
    frames.extend(load_frames(ROOT / "report" / "demo_interactive.gif", max(18, args.max_demo_frames // 3)))

    for item in slides[3:]:
        frames.extend([item] * slide_frames)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rgb_frames = [frame.convert("RGB") for frame in frames]
    if args.out.suffix.lower() == ".mp4":
        imageio.mimsave(args.out, rgb_frames, fps=args.fps)
    else:
        imageio.mimsave(args.out, rgb_frames, duration=1.0 / args.fps, loop=0)
    print(f"wrote {args.out} ({len(frames)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
