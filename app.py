"""User interface. Run with:  python -m streamlit run app.py"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from skimage.metrics import peak_signal_noise_ratio

from methods import clahe, gamma_correction, histogram_equalization

FILE_TYPES = ["png", "jpg", "jpeg", "bmp"]
METHODS = ["Gamma correction", "Histogram equalization", "CLAHE", "Compare all"]


def decode(upload):
    """Convert an uploaded file to a BGR image, or stop with a clear message."""
    data = np.frombuffer(upload.getvalue(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        st.error("This file could not be read as an image. Please try another one.")
        st.stop()
    return image


def luminance_histogram(image):
    """Count how many pixels have each brightness value from 0 to 255."""
    y = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    return cv2.calcHist([y], [0], None, [256], [0, 256]).ravel()


def show(column, title, image, reference):
    """Show one image, its PSNR (if possible) and its brightness histogram."""
    with column:
        st.subheader(title)
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if reference is not None:
            score = peak_signal_noise_ratio(reference, image, data_range=255)
            st.write(f"PSNR: **{score:.2f} dB**")
        fig, ax = plt.subplots(figsize=(4, 1.8))
        ax.fill_between(range(256), luminance_histogram(image), color="#168f96")
        ax.set(xlim=(0, 255), xlabel="Brightness (0 = black, 255 = white)", yticks=[])
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


st.set_page_config(page_title="Low-Light Image Enhancement", layout="wide")
st.title("Low-Light Image Enhancement")
st.write("Upload a dark photograph and compare three classical methods.")

with st.sidebar:
    upload = st.file_uploader("Dark photograph", FILE_TYPES)
    reference_upload = st.file_uploader(
        "Normal-light reference (optional, for PSNR)", FILE_TYPES)
    method = st.radio("Method", METHODS)
    gamma, clip, grid = 0.5, 2.0, 8
    if method in ("Gamma correction", "Compare all"):
        gamma = st.slider("Gamma (lower = brighter)", 0.1, 1.5, 0.5, 0.05)
    if method in ("CLAHE", "Compare all"):
        clip = st.slider("CLAHE clip limit (higher = more contrast)",
                         1.0, 10.0, 2.0, 0.5)
        grid = st.slider("CLAHE grid size", 2, 16, 8)

if upload is None:
    st.info("Choose a dark photograph in the sidebar to begin.")
    st.stop()

image = decode(upload)
reference = decode(reference_upload) if reference_upload else None
if reference is not None and reference.shape != image.shape:
    st.warning("The reference has a different size, so PSNR cannot be calculated.")
    reference = None

outputs = {}
if method in ("Gamma correction", "Compare all"):
    outputs["Gamma correction"] = gamma_correction(image, gamma)
if method in ("Histogram equalization", "Compare all"):
    outputs["Histogram equalization"] = histogram_equalization(image)
if method in ("CLAHE", "Compare all"):
    outputs["CLAHE"] = clahe(image, clip, grid)

columns = st.columns(len(outputs) + 1)
show(columns[0], "Input", image, reference)
for column, (title, result) in zip(columns[1:], outputs.items()):
    show(column, title, result, reference)

if len(outputs) == 1:
    ok, png = cv2.imencode(".png", next(iter(outputs.values())))
    st.download_button("Download result", png.tobytes(), "enhanced.png", "image/png")
