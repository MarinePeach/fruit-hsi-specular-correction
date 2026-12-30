"""Correct a registered hyperspectral scene with a pretrained PINN."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from models import PhysicsInformedCorrectionNet
from utils.dataset import EXAMPLE, load_scene
from utils.metrics import spectral_metrics

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "pinn_fuji_45.pth"


@torch.inference_mode()
def predict(scene, device, checkpoint=CHECKPOINT):
    bands = scene["observed"].shape[1]
    model = PhysicsInformedCorrectionNet.from_checkpoint(checkpoint, bands=bands)
    if Path(checkpoint).resolve() == CHECKPOINT:
        with np.load(EXAMPLE, allow_pickle=False) as example:
            if not np.allclose(scene["wavelength_nm"], example["wavelength_nm"],
                               rtol=0, atol=0.05):
                raise ValueError("The input wavelength grid differs from the Fuji checkpoint.")
    outputs = model.to(device)(
        torch.from_numpy(scene["observed"]).to(device),
        torch.from_numpy(scene["normals"]).to(device),
        scene["angle_deg"],
        torch.from_numpy(scene["row_col"]).to(device=device, dtype=torch.long),
        scene["grid_shape"],
    )
    return {name: value.cpu().numpy() for name, value in outputs.items()}


def write_metrics(scene, outputs, path):
    raw = spectral_metrics(scene["observed"], scene["bruise"])
    corrected = spectral_metrics(outputs["reflectance"], scene["bruise"])
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "raw", "corrected"])
        print(f"\n{'Metric':<32} {'Raw':>10} {'Corrected':>11}")
        for name, value in raw.items():
            writer.writerow([name, value, corrected[name]])
            print(f"{name:<32} {value:10.4f} {corrected[name]:11.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXAMPLE, help="Scene NPZ file")
    parser.add_argument("--checkpoint", "--weights", type=Path, default=CHECKPOINT,
                        help="PyTorch state_dict for the correction network")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, help="Output directory")
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG figures")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or --device auto.")

    default = args.input.resolve() == EXAMPLE and args.checkpoint.resolve() == CHECKPOINT
    output = args.output or ROOT / ("results" if default else f"results_{args.input.stem}")
    try:
        scene = load_scene(args.input)
        labels = scene["bruise"]
        both_classes = labels is not None and labels.any() and not labels.all()
        files = {
            "predictions.npz": True,
            "evaluation_metrics.csv": both_classes,
            "correction_maps.png": not args.no_plots,
            "spectral_comparison.png": both_classes and not args.no_plots,
        }
        for name, enabled in files.items():
            target = output / name
            if enabled and target.resolve() in (args.input.resolve(), args.checkpoint.resolve()):
                parser.error("Choose an output directory that does not overwrite an input file.")
            if not enabled and target.exists():
                print(f"Existing {target} belongs to a previous run and will not be updated.")
        pixels, bands = scene["observed"].shape
        print(f"{args.input.name} | {scene['angle_deg']:g} degrees | "
              f"{pixels} pixels | {bands} bands | {device.upper()}")
        outputs = predict(scene, device, args.checkpoint)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if any(not np.isfinite(value).all() for value in outputs.values()):
        parser.error("Non-finite prediction. Check the input and model weights.")

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "predictions.npz", **outputs, row_col=scene["row_col"],
                        wavelength_nm=scene["wavelength_nm"])
    if both_classes:
        write_metrics(scene, outputs, output / "evaluation_metrics.csv")
    else:
        print("Skipping class comparisons: both healthy and bruised labels are required.")
    rmse = np.sqrt(np.mean(outputs["residual"].astype(np.float64) ** 2))
    print(f"\nObservation reconstruction RMSE = {rmse:.7g}")
    if not args.no_plots:
        from utils.visualization import correction_maps, spectral_comparison
        correction_maps(scene, outputs, output / "correction_maps.png")
        if both_classes:
            spectral_comparison(scene, outputs, output / "spectral_comparison.png")
    print(f"Results saved in {output.resolve()}")


if __name__ == "__main__":
    main()
