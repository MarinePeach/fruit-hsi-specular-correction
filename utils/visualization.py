"""Registered correction maps and class-mean spectra."""

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

HEALTHY, BRUISED = "#087D70", "#BD492A"
INK = "#172B41"


def correction_maps(scene, outputs, path):
    band = int(np.argmin(abs(scene["wavelength_nm"] - 650.2)))
    row, col = scene["row_col"].T
    layers = [
        ("Observed", scene["observed"][:, band]),
        ("Specular", outputs["specular"][:, band]),
        ("Reflectance", outputs["reflectance"][:, band]),
    ]
    # Use a common scale so magnitudes can be compared across all three maps.
    limit = max(values.max() for _, values in layers)
    labeled = scene["bruise"] is not None
    if labeled:
        layers.append(("Tissue labels", scene["bruise"]))
    fig = Figure(figsize=(3 * len(layers), 3.85), facecolor="white")
    axes = fig.subplots(1, len(layers))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.22, top=0.82, wspace=0.07)
    for i, (title, values) in enumerate(layers):
        image = np.full(scene["grid_shape"], np.nan)
        image[row, col] = values
        ax = axes[i]
        if i == 3:
            ax.imshow(image, cmap=ListedColormap([HEALTHY, BRUISED]), vmin=0, vmax=1,
                      interpolation="nearest")
        else:
            scalar = ax.imshow(image, cmap="viridis", vmin=0, vmax=limit,
                               interpolation="nearest")
        ax.set_title(title, color=INK, fontweight="bold", fontsize=13, pad=9)
        ax.set_axis_off()
    bar = fig.colorbar(scalar, cax=fig.add_axes([0.085, 0.15, 0.58 if labeled else 0.83, 0.034]),
                       orientation="horizontal")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, labelsize=9, colors=INK)
    bar.set_label(f"Normalized signal at {scene['wavelength_nm'][band]:.1f} nm", color=INK)
    if labeled:
        fig.legend(handles=[Patch(color=HEALTHY, label="Healthy"),
                            Patch(color=BRUISED, label="Bruised")],
                   loc="center", bbox_to_anchor=(0.86, 0.14), frameon=False, ncol=2,
                   handlelength=1.1, columnspacing=1.2)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.16)


def spectral_comparison(scene, outputs, path):
    fig = Figure(figsize=(11, 4.1), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    wavelength, bruise = scene["wavelength_nm"], scene["bruise"]
    for ax, title, values in zip(axes, ("Observed spectra", "Corrected spectra"),
                                 (scene["observed"], outputs["reflectance"])):
        for mask, label, color in ((~bruise, "Healthy", HEALTHY), (bruise, "Bruised", BRUISED)):
            pixels = values[mask].astype(np.float64)
            mean, sd = pixels.mean(axis=0), pixels.std(axis=0)
            ax.fill_between(wavelength, mean - sd, mean + sd, color=color, alpha=0.14, lw=0)
            ax.plot(wavelength, mean, color=color, label=label, lw=1.7)
        ax.set_title(title, color=INK, fontweight="bold", pad=10)
        ax.set(xlim=(wavelength[0], wavelength[-1]), xlabel="Wavelength (nm)")
        ax.grid(axis="y", color="#DBE3EB", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#8999A8")
        ax.tick_params(colors=INK)
    axes[0].set_ylabel("Normalized signal")
    axes[0].legend(frameon=False, loc="upper left", title="Mean ± 1 SD")
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.12)
