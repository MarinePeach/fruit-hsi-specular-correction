"""Spectral and geometric fusion with gated specular prediction."""

from contextlib import nullcontext
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .physics import (
    Geometry, PhysicalReconstruction, PointCloudEncoder, ReflectanceDecoder,
)


class SpecBlock(nn.Module):
    """Append one descriptor computed over the original spectral bands."""

    def __init__(self, statistic: str, bands: int = 224):
        super().__init__()
        self.statistic = statistic
        self.bands = bands

    def forward(self, x: Tensor) -> Tensor:
        bands = x[:, :self.bands]
        if self.statistic == "mean":
            feature = bands.mean(dim=1, keepdim=True)
        elif self.statistic == "std":
            feature = bands.std(dim=1, keepdim=True) + 1e-6
        elif self.statistic == "max":
            feature = bands.amax(dim=1, keepdim=True)
        else:
            raise ValueError(f"Unknown spectral statistic: {self.statistic}")
        # Preserve the layout used for spectral reductions.
        if x.stride(0) == 1:
            return torch.cat((x.T, feature.T), dim=0).T
        return torch.cat((x, feature), dim=1)

    def extra_repr(self):
        return f"statistic={self.statistic}"


class HyperspectralEncoder(nn.Module):
    """Extend each spectrum with intensity, dispersion and peak features."""

    def __init__(self, bands):
        super().__init__()
        self.spec_block1 = SpecBlock("mean", bands)
        self.spec_block2 = SpecBlock("std", bands)
        self.spec_block3 = SpecBlock("max", bands)

    def forward(self, observed: Tensor) -> Tensor:
        x = self.spec_block1(observed)
        x = self.spec_block2(x)
        return self.spec_block3(x)


class FeatureFusion(nn.Module):
    def forward(self, spectral: Tensor, geometry: Geometry) -> Tensor:
        bands, statistics = spectral[:, :-3], spectral[:, -3:]
        return torch.cat((bands, geometry.features, statistics), dim=1)


class BottleneckBlock(nn.Module):
    def __init__(self, inputs, dropout):
        super().__init__()
        self.linear = nn.Linear(inputs, 256)
        self.norm = nn.LayerNorm(256)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        return self.dropout(self.activation(self.norm(self.linear(x))))


class SharedBottleneck(nn.Module):
    def __init__(self, bands):
        super().__init__()
        self.block1 = BottleneckBlock(bands + 5 + 3, 0.1)
        self.block2 = BottleneckBlock(256, 0.1)
        self.block3 = BottleneckBlock(256, 0.0)

    def forward(self, x):
        return self.block3(self.block2(self.block1(x)))


class SpatialFeatureRestoration(nn.Module):
    """Scatter valid pixels onto the registered image grid."""

    def forward(self, features: Tensor, row_col: Tensor, grid_shape: tuple[int, int]):
        height, width = grid_shape
        if row_col.shape != (len(features), 2) or row_col.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected one integer (row, column) pair per pixel.")
        row, col = row_col.unbind(dim=1)
        if ((row < 0) | (row >= height) | (col < 0) | (col >= width)).any():
            raise ValueError("Pixel coordinates outside the image grid.")
        if torch.unique(row * width + col).numel() != len(features):
            raise ValueError("Duplicate pixel coordinates.")
        grid = features.new_zeros((1, features.size(1), height, width))
        grid[0, :, row, col] = features.T
        return grid


class GeometricGate(nn.Module):
    def forward(self, logits: Tensor, geometry: Geometry) -> Tensor:
        return F.softplus(logits) * geometry.modulation * geometry.half_alignment


class SpecularDecoder(nn.Module):
    """Estimate specular spectra on the registered grid."""

    def __init__(self, bands):
        super().__init__()
        self.restore = SpatialFeatureRestoration()
        self.conv_block = nn.Sequential(nn.Conv2d(256, 128, kernel_size=1), nn.GELU())
        self.output_projection = nn.Conv2d(128, bands, kernel_size=1)
        self.gate = GeometricGate()

    def forward(self, latent: Tensor, geometry: Geometry, row_col: Tensor,
                grid_shape: tuple[int, int]) -> Tensor:
        grid = self.restore(latent, row_col, grid_shape)
        precision = (torch.backends.cudnn.flags(enabled=True, allow_tf32=False)
                     if latent.is_cuda else nullcontext())
        with precision:
            logits = self.output_projection(self.conv_block(grid))
        row, col = row_col.unbind(dim=1)
        valid = logits[0, :, row, col].T.contiguous()
        return self.gate(valid, geometry)


class PhysicsInformedCorrectionNet(nn.Module):
    """Inference for registered observations and unit normals in the camera frame."""

    def __init__(self, bands: int = 224):
        super().__init__()
        self.hsi_encoder = HyperspectralEncoder(bands)
        self.point_cloud_encoder = PointCloudEncoder()
        self.fusion = FeatureFusion()
        self.bottleneck = SharedBottleneck(bands)
        self.specular_decoder = SpecularDecoder(bands)
        self.reflectance_decoder = ReflectanceDecoder()
        self.reconstruction = PhysicalReconstruction()

    def forward(self, observed: Tensor, normals: Tensor, angle_deg: float,
                row_col: Tensor, grid_shape: tuple[int, int]):
        spectral = self.hsi_encoder(observed)
        geometry = self.point_cloud_encoder(normals, angle_deg)
        latent = self.bottleneck(self.fusion(spectral, geometry))
        specular = self.specular_decoder(latent, geometry, row_col, grid_shape)
        reflectance, diffuse = self.reflectance_decoder(
            observed, specular, geometry.illumination
        )
        reconstructed, residual = self.reconstruction(observed, diffuse, specular)
        return {
            "reflectance": reflectance,
            "specular": specular,
            "diffuse": diffuse,
            "reconstructed": reconstructed,
            "residual": residual,
        }

    @classmethod
    def from_checkpoint(cls, path: Path, bands: int | None = None):
        """Load a native state dictionary and check its spectral dimensions."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        key = "specular_decoder.output_projection.weight"
        projection = state.get(key) if isinstance(state, dict) else None
        if not isinstance(projection, Tensor) or projection.ndim != 4:
            raise ValueError("Expected a PhysicsInformedCorrectionNet state_dict.")
        expected = projection.shape[0]
        if bands is not None and bands != expected:
            raise ValueError(f"Checkpoint expects {expected} bands, input has {bands}.")
        model = cls(bands=expected)
        model.load_state_dict(state, strict=True)
        return model.eval()
