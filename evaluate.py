"""Tune the methods on LOL training pairs, then evaluate them on the test pairs.

Usage:  python evaluate.py --data data/LOL

Expected folders:
    data/LOL/our485/low, data/LOL/our485/high   (used for tuning only)
    data/LOL/eval15/low, data/LOL/eval15/high   (used for final results)
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files without opening a window
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from methods import clahe, gamma_correction, histogram_equalization

GAMMAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
CLIP_LIMITS = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def read_image(path):
    """Read a BGR image; also works when the path has non-English letters."""
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def psnr(reference, image):
    """PSNR in dB. Higher means closer to the normal-light reference."""
    return float(peak_signal_noise_ratio(reference, image, data_range=255))


def luminance_histogram(image):
    """Count how many pixels have each brightness value from 0 to 255."""
    y = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    return cv2.calcHist([y], [0], None, [256], [0, 256]).ravel()


def find_pairs(folder):
    """Match each low-light image with the normal-light image of the same name."""
    low, high = folder / "low", folder / "high"
    if not low.is_dir() or not high.is_dir():
        raise SystemExit(f"Dataset folder not found: {low} and {high}")
    pairs = [(p, high / p.name) for p in sorted(low.iterdir())
             if p.suffix.lower() in EXTENSIONS and (high / p.name).exists()]
    if not pairs:
        raise SystemExit(f"No image pairs found in {folder}")
    return pairs


def best_parameter(images, method, candidates):
    """Return the candidate value with the highest average PSNR."""
    scores = [np.mean([psnr(high, method(low, value)) for low, high in images])
              for value in candidates]
    for value, score in zip(candidates, scores):
        print(f"    {value}: {score:.2f} dB")
    return candidates[int(np.argmax(scores))]


def save_figure(name, images, output):
    """Save the images in one row, with their brightness histograms below."""
    fig, axes = plt.subplots(2, len(images), figsize=(3.4 * len(images), 5.2))
    for column, (title, image) in enumerate(images.items()):
        axes[0, column].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, column].set_title(title)
        axes[0, column].axis("off")
        axes[1, column].fill_between(range(256), luminance_histogram(image),
                                     color="#168f96")
        axes[1, column].set(xlim=(0, 255), xlabel="Brightness", yticks=[])
    axes[1, 0].set_ylabel("Pixel count")
    fig.tight_layout()
    fig.savefig(output / f"comparison_{name}.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/LOL"))
    parser.add_argument("--output", type=Path, default=Path("results/lol"))
    parser.add_argument("--tune-count", type=int, default=50,
                        help="number of training pairs used for tuning")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # Step 1: choose parameters using training images only.
    train = find_pairs(args.data / "our485")
    step = max(1, len(train) // args.tune_count)
    train = train[::step][:args.tune_count]  # spread evenly over the set
    images = [(read_image(a), read_image(b)) for a, b in train]
    print(f"Tuning on {len(images)} training pairs")
    print("  gamma:")
    gamma = best_parameter(images, gamma_correction, GAMMAS)
    print("  CLAHE clip limit:")
    clip = best_parameter(images, clahe, CLIP_LIMITS)
    print(f"Selected: gamma = {gamma}, clip limit = {clip}\n")

    # Step 2: measure the final results on images not used for tuning.
    rows = []
    for low_path, high_path in find_pairs(args.data / "eval15"):
        low, high = read_image(low_path), read_image(high_path)
        results = {
            "Input": low,
            "Gamma": gamma_correction(low, gamma),
            "Hist. eq.": histogram_equalization(low),
            "CLAHE": clahe(low, clip),
        }
        rows.append([low_path.name] + [psnr(high, r) for r in results.values()])
        save_figure(low_path.stem, {**results, "Reference": high}, args.output)

    header = ["Image", "Input", "Gamma", "Hist. eq.", "CLAHE"]
    average = ["AVERAGE"] + [float(np.mean(c)) for c in list(zip(*rows))[1:]]
    with open(args.output / "psnr.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in rows + [average]:
            writer.writerow([row[0]] + [f"{v:.2f}" for v in row[1:]])
    (args.output / "parameters.txt").write_text(
        f"gamma = {gamma}\nclip_limit = {clip}\ntuning_pairs = {len(images)}\n"
        f"test_pairs = {len(rows)}\n", encoding="utf-8")

    print(f"Average PSNR on {len(rows)} test pairs (higher is better)")
    for name, value in zip(header[1:], average[1:]):
        print(f"  {name:10s} {value:.2f} dB")
    print(f"\nTable and figures saved in: {args.output}")


if __name__ == "__main__":
    main()
