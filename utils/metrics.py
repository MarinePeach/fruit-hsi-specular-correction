"""Full-scene spectral statistics for two tissue classes."""

import numpy as np


def spectral_metrics(spectra, bruise):
    """Use class centroids and population SD at each wavelength."""
    values = np.asarray(spectra, dtype=np.float64)
    healthy, bruised = values[~bruise], values[bruise]
    if not len(healthy) or not len(bruised):
        raise ValueError("Both tissue classes are required for spectral metrics.")
    h, b = healthy.mean(axis=0), bruised.mean(axis=0)
    difference = np.abs(h - b)
    metrics = {
        "Mean spectral difference": difference.mean(),
        "Maximum spectral difference": difference.max(),
        "Centroid distance": np.linalg.norm(difference),
    }
    for tissue, pixels, center in (("healthy", healthy, h), ("bruised", bruised, b)):
        sd = pixels.std(axis=0)
        centered = pixels - pixels.mean(axis=1, keepdims=True)
        reference = center - center.mean()
        denominator = np.linalg.norm(centered, axis=1) * np.linalg.norm(reference)
        metrics[f"Mean SD ({tissue})"] = sd.mean()
        metrics[f"Mean CV ({tissue})"] = (sd / (center + 1e-8)).mean()
        metrics[f"Mean distance ({tissue})"] = np.linalg.norm(pixels - center, axis=1).mean()
        metrics[f"Mean correlation ({tissue})"] = ((centered @ reference) / (denominator + 1e-8)).mean()
    return metrics
