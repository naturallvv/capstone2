import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def colorize(segmentation):
    segmentation = np.asarray(segmentation).astype(np.int64)
    unique_ids = np.unique(segmentation)
    output = np.zeros((*segmentation.shape, 3), dtype=np.uint8)

    rng = np.random.default_rng(1234)
    colors = {0: np.array([0, 0, 0], dtype=np.uint8)}
    for seg_id in unique_ids:
        if int(seg_id) not in colors:
            colors[int(seg_id)] = rng.integers(40, 256, size=3, dtype=np.uint8)
        output[segmentation == seg_id] = colors[int(seg_id)]
    return output


def main():
    parser = argparse.ArgumentParser(description="Colorize a segmentation label PNG.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    segmentation = np.array(Image.open(args.input))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colorize(segmentation)).save(output)
    print(f"Saved colorized segmentation to: {output.resolve()}")


if __name__ == "__main__":
    main()
