"""Count the thin boxes and show the crop correction on 6 training images.

Run from the project root:
    python scripts/stage1_boxes.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.crop import crop_garment, widen_box
from stylematch.data import SPLITS, load_image, load_metadata

OUT = ROOT / "outputs" / "stage1"
IMAGE_WIDTH = 256  # all In-shop images are 256x256 (checked by prepare_data.py)


def width(record):
    return record["box"][2] - record["box"][0]


def height(record):
    return record["box"][3] - record["box"][1]


def is_thin(record):
    return 2 * width(record) < height(record)


def print_counts():
    everything = []
    print(f"{'split':12} {'images':>6} {'width < height/2':>17} {'width < 20 px':>14}")
    for split in SPLITS:
        records = load_metadata(split)
        everything += records
        print(f"{split:12} {len(records):6} {sum(map(is_thin, records)):17} {sum(width(r) < 20 for r in records):14}")
    thin = [r for r in everything if is_thin(r)]
    print(f"{'total':12} {len(everything):6} {len(thin):17} {sum(width(r) < 20 for r in everything):14}")

    shifted = 0
    for r in thin:
        x1, _, x2, _ = widen_box(r["box"], IMAGE_WIDTH)
        shifted += abs((x1 + x2) - (r["box"][0] + r["box"][2])) > 1  # centre moved
    print(f"widened boxes shifted because they reached the image border: {shifted}")

    for view in ("front", "side", "back", "full", "additional", "flat"):
        same_view = [r for r in everything if r["path"].endswith(f"_{view}.jpg")]
        print(f"  {view:10} {sum(map(is_thin, same_view)):4} thin of {len(same_view):4} images")


def thinnest(count):
    """The narrowest training boxes, at most one per item so the examples differ."""
    chosen = {}
    for r in sorted(load_metadata("train"), key=width):
        chosen.setdefault(r["item_id"], r)
    return list(chosen.values())[:count]


def draw(records, corrected, filename, title):
    """Top row: full image with the box. Bottom row: the resulting crop."""
    fig, axes = plt.subplots(2, len(records), figsize=(2.6 * len(records), 6))
    for r, (top, bottom) in zip(records, axes.T):
        image = load_image(r)
        x1, y1, x2, y2 = widen_box(r["box"], image.shape[1]) if corrected else r["box"]
        crop = crop_garment(image, r["box"]) if corrected else image[y1:y2, x1:x2]
        top.imshow(image)
        top.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", linewidth=1.5))
        top.set_title(f"{r['category']}\n{r['item_id']}\n{Path(r['path']).name}", fontsize=8)
        bottom.imshow(crop)
        bottom.set_title(f"crop {x2 - x1} x {y2 - y1} px", fontsize=9)
        top.axis("off"), bottom.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=130)
    plt.close(fig)
    print(f"saved outputs/stage1/{filename}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print_counts()
    records = thinnest(6)
    for r in records:
        print(f"  {r['path']}  {width(r)}x{height(r)}  {r['box']} -> {widen_box(r['box'], IMAGE_WIDTH)}")
    draw(records, False, "thin_boxes_before.png", "Thin boxes: original annotation (train)")
    draw(records, True, "thin_boxes_after.png", "Same images after widening to half the height (train)")


if __name__ == "__main__":
    main()
