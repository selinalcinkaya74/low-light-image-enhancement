"""Enhance one image or an entire folder; optionally evaluate paired references."""
import argparse
import csv
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from methods import gamma_correction, histogram_equalization, clahe


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return image


def process(path, output, reference_dir, args):
    original = read_image(path)
    images = {'Input': original, 'Gamma': gamma_correction(original, args.gamma),
              'Histogram': histogram_equalization(original),
              'CLAHE': clahe(original, args.clip_limit, args.tile_size)}
    destination = output / path.name.replace('.', '_')
    destination.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    rows = []
    reference = None
    if reference_dir:
        reference = read_image(reference_dir / path.name)
        if reference.shape != original.shape:
            raise ValueError(f'Reference dimensions differ: {path.name}')
        if min(reference.shape[:2]) < 7:
            raise ValueError('SSIM requires image dimensions of at least 7 pixels')
    for column, (name, image) in enumerate(images.items()):
        if not cv2.imwrite(str(destination / f'{name.lower()}.png'), image):
            raise OSError('Image write failed')
        axes[0, column].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, column].set_title(name)
        axes[0, column].axis('off')
        luminance = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        axes[1, column].hist(luminance.ravel(), bins=256, range=(0, 256), color='#147d92')
        axes[1, column].set(xlabel='Luminance', ylabel='Pixel count', xlim=(0, 255))
        if reference is not None:
            rows.append({'image': path.name, 'method': name,
                         'psnr_db': peak_signal_noise_ratio(reference, image, data_range=255),
                         'ssim': structural_similarity(reference, image, channel_axis=2, data_range=255)})
    fig.tight_layout()
    fig.savefig(destination / 'comparison.png', dpi=130)
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--reference-dir', type=Path)
    parser.add_argument('--gamma', type=float, default=0.5)
    parser.add_argument('--clip-limit', type=float, default=2.0)
    parser.add_argument('--tile-size', type=int, default=8)
    args = parser.parse_args()
    if not args.input.exists():
        parser.error('Input path does not exist')
    paths = [args.input] if args.input.is_file() else sorted(p for p in args.input.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})
    if not paths:
        parser.error('No supported images found')
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        rows.extend(process(path, args.output, args.reference_dir, args))
    if rows:
        with (args.output / 'metrics.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['image', 'method', 'psnr_db', 'ssim'])
            writer.writeheader()
            writer.writerows(rows)
    print(f'Processed {len(paths)} image(s). Results: {args.output.resolve()}')


if __name__ == '__main__':
    main()
