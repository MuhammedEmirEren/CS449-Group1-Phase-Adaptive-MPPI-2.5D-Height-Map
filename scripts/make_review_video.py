"""Write a slowed-down review video: agent | wrist side by side, labelled per frame.

Each frame shows the state index, time and the FSM phase/status computed by the
annotation run, so a reviewer can pause exactly at an event. Reads a case
directory written by scripts/annotate_phases.py (labels.npz) and the raw episode.

Example:
  .venv\\Scripts\\python scripts/make_review_video.py --case task07_init000_seed0 --fps 4
"""

import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
RUN = "20261019T210917210892Z"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="e.g. task03_init002_seed0")
    parser.add_argument("--analysis", default="strict", help="strict or provisional")
    parser.add_argument("--fps", type=float, default=4.0, help="playback speed (recording is 20)")
    parser.add_argument("--scale", type=int, default=2, help="pixel upscaling factor")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    case_dir = REPO / "outputs/phases/offline" / args.analysis / RUN / args.case
    episode = REPO / "data/nominal" / RUN / args.case
    with np.load(case_dir / "labels.npz", allow_pickle=False) as labels:
        phases, statuses = labels["state_phase"], labels["state_status"]
        times = labels["time_s"]
    output = args.output or REPO / "outputs/phases/review/videos" / f"{args.case}_{args.analysis}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    readers = [imageio.get_reader(str(episode / f"{name}.mp4")) for name in ("agent", "wrist")]
    writer = imageio.get_writer(str(output), fps=args.fps, macro_block_size=1)
    try:
        for index, (agent, wrist) in enumerate(zip(*readers)):
            if index >= len(phases):
                break
            frame = np.concatenate([agent, wrist], axis=1)
            image = Image.fromarray(frame).resize((frame.shape[1] * args.scale,
                                                   (frame.shape[0] + 0) * args.scale))
            canvas = Image.new("RGB", (image.width, image.height + 28), "black")
            canvas.paste(image, (0, 28))
            draw = ImageDraw.Draw(canvas)
            text = (f"s{index}  t={times[index] - times[0]:.2f}s  {phases[index]}  "
                    f"[{statuses[index]}]   left: agent   right: wrist")
            draw.text((6, 7), text, fill="yellow" if statuses[index] == "running" else "red")
            writer.append_data(np.asarray(canvas))
    finally:
        writer.close()
        for reader in readers:
            reader.close()
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
