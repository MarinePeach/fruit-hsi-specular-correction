"""Per-pixel illumination geometry and the physical operators in Eqs. (2)–(4)."""

from math import cos, radians, sin
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Geometry(NamedTuple):
    features: Tensor
    illumination: Tensor
    half_alignment: Tensor
    modulation: Tensor


class SurfaceGeometryBlock(nn.Module):
    """Use unit normals supplied by the data loader and two symmetric lights."""

    def forward(self, normals: Tensor, angle_deg: float):
        theta = radians(angle_deg)
        x, z = sin(theta), cos(theta)
        left = F.normalize(normals.new_tensor([-x, 0, z]), dim=0)
        right = F.normalize(normals.new_tensor([x, 0, z]), dim=0)
        view = normals.new_tensor([0, 0, 1])
        light = F.normalize((left + right) / 2, dim=0)
        h1 = F.normalize(left + view, dim=0)
        h2 = F.normalize(right + view, dim=0)
        return light, h1, h2, view


class BlinnPhongGeometryBlock(nn.Module):
    """The order of these five channels is fixed by the pretrained weights."""

    def forward(self, normals, light, h1, h2, view):
        nl = (normals @ light).clamp(0.05, 1.0)
        nh1 = (normals @ h1).clamp(0.0, 1.0)
        nh2 = (normals @ h2).clamp(0.0, 1.0)
        nv = (normals @ view).clamp(0.0, 1.0)
        return torch.stack((nl, nh1, nh2, torch.maximum(nh1, nh2), nv), dim=1)


class PointCloudEncoder(nn.Module):
    """Fixed angular features for fusion and learned modulation for the gate."""

    def __init__(self):
        super().__init__()
        self.surface = SurfaceGeometryBlock()
        self.blinn_phong = BlinnPhongGeometryBlock()
        self.modulation = nn.Sequential(
            nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1), nn.Sigmoid()
        )

    def forward(self, normals: Tensor, angle_deg: float) -> Geometry:
        directions = self.surface(normals, angle_deg)
        features = self.blinn_phong(normals, *directions)
        return Geometry(features, features[:, :1], features[:, 3:4],
                        self.modulation(features))


class ReflectanceDecoder(nn.Module):
    """Invert Eq. (3) and compute the Lambertian contribution to Eq. (2)."""

    def forward(self, observed, specular, illumination):
        # The geometry block already floors the illumination at 0.05.
        reflectance = ((observed - specular) / (illumination + 1e-6)).clamp(0, 1.5)
        return reflectance, reflectance * illumination


class PhysicalReconstruction(nn.Module):
    def forward(self, observed, diffuse, specular):
        reconstructed = diffuse + specular
        return reconstructed, observed - reconstructed
