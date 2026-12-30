# [fruit-hsi-specular-correction](https://github.com/MarinePeach/fruit-hsi-specular-correction)

PINN inference code for [Physics-informed specular-reflection correction improves hyperspectral detection of hidden bruises in fruit](https://doi.org/10.1016/j.postharvbio.2026.114971).

## Quick start

With Python 3.11, run the bundled Fuji apple example (45° illumination) from the project directory.

```bash
python -m pip install -r requirements.txt
python inference.py
```

The example scene was used for model fitting. Its statistics describe that scene. During inference, labels are used only for evaluation and plotting.

## Custom scenes

```bash
python inference.py --input scene.npz --checkpoint model.pth --output results_scene
```

Use a PyTorch `state_dict` for `PhysicsInformedCorrectionNet` with matching bands, wavelength order and intensity scale. Omit `--checkpoint` to use the Fuji weights (224 bands on the [example wavelength grid](data/fuji_45.npz), `global_max=12426`). Use `--device cpu` to force CPU execution or `--no-plots` to skip figures.

Supply one NPZ file per scene with aligned pixels in the same order across arrays.

| Field | Shape | Description |
|---|---|---|
| `spectra` | N × B | Observed intensities before normalization |
| `normals` | N × 3 | Nonzero surface normals in camera coordinates, normalized on load |
| `row_col` | N × 2 | Unique zero-based integer pixel coordinates |
| `wavelength_nm` | B | Increasing band centers in nm |
| `angle_deg` | scalar | Angle of each symmetric light from the viewing axis in degrees |
| `global_max` | scalar | Positive divisor for the observed intensities |
| `grid_shape` | 2 | Optional image height and width, inferred from coordinates if omitted |
| `bruise` | N | Optional tissue labels (0 healthy, 1 bruised) |

## Outputs

The example writes to `results/` and custom runs to `results_<input stem>/` by default. Read `reflectance` from `predictions.npz` for normalized corrected spectra in input pixel order. Correction maps are available without labels. With both tissue classes, the script also produces `evaluation_metrics.csv` and a comparison of mean spectra.

## License

[MIT](LICENSE) covers the code and documentation. The [pretrained weights](checkpoints/LICENSE) and [example data](data/LICENSE) are licensed under CC BY-NC 4.0.
