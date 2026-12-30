"""Read registered spectra and surface normals in pixel order."""

from pathlib import Path

import numpy as np

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "fuji_45.npz"


def _field(archive, name, shape, kinds="iuf"):
    if name not in archive.files:
        raise ValueError(f"Missing input field: {name}")
    value = archive[name]
    if value.dtype.kind not in kinds or value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Invalid {name}: expected finite values of shape {shape}.")
    return value


def load_scene(path: Path) -> dict:
    path = Path(path)
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected an NPZ scene file.")
    with archive:
        spectra = archive.get("spectra")
        if spectra is None or spectra.ndim != 2:
            raise ValueError("Expected spectra with shape (pixels, bands).")
        pixels, bands = spectra.shape
        if pixels == 0 or bands < 2 or spectra.dtype.kind not in "iuf":
            raise ValueError("Expected at least one pixel and two numeric bands.")
        normals = _field(archive, "normals", (pixels, 3)).astype(np.float32)
        coords = _field(archive, "row_col", (pixels, 2), "iu")
        wavelengths = _field(archive, "wavelength_nm", (bands,))
        scale = np.float32(_field(archive, "global_max", ()))
        angle = float(_field(archive, "angle_deg", ()))
        if "grid_shape" in archive.files:
            grid = tuple(map(int, _field(archive, "grid_shape", (2,), "iu")))
        elif path.resolve() == EXAMPLE:
            grid = (86, 80)
        else:
            grid = tuple(int(x) + 1 for x in coords.max(axis=0))

        labels = None
        if "bruise" in archive.files:
            labels = _field(archive, "bruise", (pixels,), "biuf")
            if not np.isin(labels, [0, 1]).all():
                raise ValueError("bruise labels must be 0 or 1.")
            labels = labels.astype(bool)

    if np.any(coords < 0) or any(int(i) >= size for i, size in zip(coords.max(axis=0), grid)):
        raise ValueError("row_col indices must be zero-based and inside grid_shape.")
    if grid[0] * grid[1] > np.iinfo(np.int32).max:
        raise ValueError("Image grid is too large. Check row_col and grid_shape.")
    if not np.all(wavelengths[1:] > wavelengths[:-1]):
        raise ValueError("Wavelengths must be in increasing order.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("global_max must be finite and positive.")
    observed = spectra.astype(np.float32) / scale
    if not np.isfinite(observed).all():
        raise ValueError("Non-finite normalized spectra.")
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Surface normals must have finite, nonzero lengths.")
    return {
        "observed": observed,
        "normals": normals / (norms + 1e-8),
        "angle_deg": angle,
        "row_col": coords,
        "grid_shape": grid,
        "wavelength_nm": wavelengths,
        "bruise": labels,
    }
