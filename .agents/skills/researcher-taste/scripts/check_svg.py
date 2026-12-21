"""Screen explicit SVG text sizes at a specified print width. Python 3.9+."""
import argparse
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def measure(path, width):
    """Return (pt, sample) pairs and a count of unsupported text runs."""
    root = ET.parse(path).getroot()
    box = re.split(r"[,\s]+", root.get("viewBox", "").strip())
    if len(box) != 4 or not 0 < float(box[2]) < math.inf:
        raise ValueError("Expected an SVG with a positive viewBox width")
    factor = width * 72 / float(box[2])
    sizes, skipped = [], []

    def visit(node, scaled=False):
        transform = node.get("transform", "")
        style = node.get("style", "")
        scaled = scaled or bool(re.search(r"(?:scale|matrix|skewX|skewY)\s*\(", transform)
                                or "transform:" in style)
        if node.tag.split("}")[-1] in ("text", "tspan") and (node.text or "").strip():
            inline = re.search(r"(?:^|;)\s*font-size:\s*([^;]+)", style)
            size = (inline[1] if inline else node.get("font-size", "")).strip()
            match = re.fullmatch(r"(\d+(?:\.\d+)?)(?:px)?", size)
            if match and not scaled:
                sizes.append((float(match[1]) * factor, node.text.strip()))
            else:
                skipped.append(node)
        for child in node:
            visit(child, scaled)

    visit(root)
    return sizes, len(skipped)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("svg", nargs="+", type=Path)
    parser.add_argument("--width", type=float, required=True, help="Placed width in inches")
    parser.add_argument("--min-pt", type=float, default=6.5)
    args = parser.parse_args(argv)
    if not all(0 < v < math.inf for v in (args.width, args.min_pt)):
        parser.error("Width and minimum size must be positive and finite")
    print("Screening explicit text only. Inspect paths, CSS, skipped text and overlaps visually.")
    failed = False
    for path in args.svg:
        try:
            sizes, skipped = measure(path, args.width)
            if not sizes:
                raise ValueError("No measurable text")
        except (ET.ParseError, ValueError, OSError) as err:
            print(f"{path.name}: {err}")
            failed = True
            continue
        smallest, label = min(sizes)
        below = sum(size < args.min_pt for size, _ in sizes)
        print(f"{path.name}: {below}/{len(sizes)} below {args.min_pt:g} pt, "
              f"min {smallest:.2f} pt ({label[:40]!r}), {skipped} skipped.")
        if below:
            failed = True
            if smallest > 0:
                required = math.ceil(100 * args.width * args.min_pt / smallest) / 100
                print(f"Reflow or use at least {required:.2f} inches for measured labels.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
