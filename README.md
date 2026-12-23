# Low-Light Image Enhancement
### Using Classical Image Processing Techniques

**Author:** Selin Alçınkaya · **Student ID:** 220212062  
**Course:** Digital Image Processing · Term Project

## Project goal
Low-light photographs often hide details and have weak contrast. This project compares three classical methods for improving visibility while reviewing color changes, noise amplification and over-enhancement. No model training is involved.

## Methods
| Method | Implementation | Default |
| --- | --- | --- |
| Gamma correction | Lookup table: `output = 255 * (input/255)^gamma` on BGR channels | gamma = 0.5 |
| Histogram equalization | Global equalization of the Y channel in YCrCb | OpenCV equalizeHist |
| CLAHE | Local contrast enhancement on the Y channel in YCrCb | clip limit = 2.0, grid = 8×8 |

In this implementation gamma below 1 brightens the image. Luminance-only equalization retains the chroma channels, although conversion and clipping can still change perceived colors.

## Current status
- Three enhancement methods implemented.
- Single-image and folder processing implemented.
- Side-by-side comparisons and luminance histograms implemented.
- Interactive user interface implemented (`app.py`).
- Parameter tuning and paired LOL evaluation script implemented (`evaluate.py`).
- Optional paired-reference PSNR and SSIM evaluation implemented.
- Synthetic demonstration included below.
- - LOL experiment completed on the 15 `eval15` test pairs (see Results).

## Report and presentation
- [Project report](report.pdf)
- [Presentation, 5 slides](presentation.pdf)

## Results
Average PSNR on the 15 LOL test pairs. Higher means closer to the normal-light reference.

| Method | Average PSNR | Best on |
| --- | --- | --- |
| Unprocessed input | 7.77 dB | 0 images |
| Gamma correction (gamma = 0.3) | **16.66 dB** | 8 images |
| Histogram equalization | 14.24 dB | 6 images |
| CLAHE (clip limit = 8) | 12.90 dB | 1 image |

The settings were chosen on 50 separate training pairs. No method was best for every image.

## Demonstration
![Synthetic low-light demonstration](results/demo/input_png/comparison.png)

Input: the scikit-image astronaut photograph, artificially darkened with exponent 2.5. This is a functional demonstration, not a realistic simulation of low-light sensor noise. Run `python demo.py` to reproduce the figure. The original sample is credited to NASA and distributed with scikit-image.

## Setup (macOS / Linux)
Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

Windows activation: `.venv\Scripts\activate`.

## Run the user interface
```bash
python -m streamlit run app.py
```
Upload a dark photograph, choose a method and move the sliders. Uploading the matching normal-light photograph as well shows PSNR.

## Run the LOL experiment
Place the dataset in `data/LOL/our485` and `data/LOL/eval15` (each with `low` and `high` folders), then run:
```bash
python evaluate.py --data data/LOL
```
Gamma and the CLAHE clip limit are chosen on 50 training pairs from `our485`. Final PSNR is measured on the separate `eval15` pairs. The table, selected parameters and figures are saved in `results/lol/`.

## Use your own image from the command line
```bash
python main.py --input path/to/photo.jpg --output results/my_photo
```

Process a folder (non-recursive):
```bash
python main.py --input data/LOL/eval15/low --output results/lol --reference-dir data/LOL/eval15/high
```

Optional parameters: `--gamma 0.5 --clip-limit 2.0 --tile-size 8`.
All processing uses the original image dimensions. The script saves PNG outputs, a comparison with histograms per input, and `metrics.csv` when references are supplied. Reference files must have identical filenames and dimensions; missing or incompatible references cause an error.

## Dataset and evaluation plan
Use the paired low-light and normal-light photographs from the [official LOL project page](https://daooshee.github.io/BMVC2018website/). Download separately, follow the dataset's usage terms and keep dataset images out of Git. See `data/README.md`.

Use the evaluation split for reporting. If adjusting parameters, use only training images and fix parameters before evaluation. Compare the unprocessed baseline and all three outputs against the corresponding normal-light reference. PSNR (dB) and SSIM are calculated on the three color channels with data range 255. Higher values mean closer reference similarity, but do not fully capture perceived image quality. Review noise, halos, saturation and loss of detail visually as well. Report the image count, settings and per-method averages alongside the CSV. 

## Files
- `methods.py`: gamma, histogram equalization and CLAHE.
- `main.py`: processing, figures and optional reference evaluation.
- `app.py`: user interface.
- `evaluate.py`: parameter tuning and LOL evaluation.
- `demo.py`: reproducible synthetic demonstration.
- `requirements.txt`: dependencies.
- `results/demo/`: generated demonstration outputs.
- `data/README.md`: dataset placement instructions.

## References
- Wei et al., *Deep Retinex Decomposition for Low-Light Enhancement*, BMVC 2018. [Project and dataset](https://daooshee.github.io/BMVC2018website/).
- [OpenCV histogram equalization and CLAHE documentation](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html).
- [scikit-image sample data documentation](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).

## Limitations
Classical enhancement cannot recover missing detail, may amplify existing noise and can overexpose bright areas. Defaults are illustrative, not optimized benchmark settings. Dependency ranges permit updates; use the included `requirements-tested.txt` to reproduce the dependency versions used for the demonstration.
