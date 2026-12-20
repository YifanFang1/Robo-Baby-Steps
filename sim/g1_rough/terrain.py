"""Procedural terrain for the G1 rough-ground task (v1.5).

A single MuJoCo heightfield laid out as a grid of square tiles:
  - rows along x = difficulty levels (level 0 is flat, the last level is hardest)
  - columns along y = terrain types, cycling through
      0 rough:  random bumps, amplitude grows with level (up to max_rough_m)
      1 mound:  pyramid rising to a flat platform, slope grows with level
      2 pit:    inverted pyramid down to a flat platform
    slopes also carry a little roughness.
Each tile has a flat platform in its centre where robots spawn. A flat border
surrounds the grid so robots don't walk off the edge.

Heights are generated once from a fixed seed, so every run sees the same ground.
`TerrainLookup` gives the ground height under any (x, y), which the task uses to
measure pelvis and foot heights relative to the ground instead of z = 0.
"""

from dataclasses import dataclass, field
import math

import mujoco
import numpy as np
import torch


@dataclass
class TerrainConfig:
  levels: int = 10
  cols: int = 6
  tile_m: float = 8.0
  res_m: float = 0.1
  border_m: float = 16.0
  platform_m: float = 1.5
  max_slope_deg: float = 15.0
  max_rough_m: float = 0.05
  slope_rough_frac: float = 0.3  # roughness on slope tiles, as a fraction of the rough tiles'
  seed: int = 0


@dataclass
class Terrain:
  cfg: TerrainConfig
  heights: np.ndarray  # (ny, nx) metres; rows along y, columns along x (MuJoCo order)
  origin: tuple = field(default=(0.0, 0.0))  # world (x, y) of sample [0, 0]

  def tile_center(self, level: int, col: int) -> tuple[float, float]:
    c = self.cfg
    return (c.border_m + (level + 0.5) * c.tile_m, c.border_m + (col + 0.5) * c.tile_m)

  def height_at(self, x: float, y: float) -> float:
    c = self.cfg
    ix = int(round((x - self.origin[0]) / c.res_m))
    iy = int(round((y - self.origin[1]) / c.res_m))
    return float(self.heights[np.clip(iy, 0, self.heights.shape[0] - 1), np.clip(ix, 0, self.heights.shape[1] - 1)])


def generate(cfg: TerrainConfig) -> Terrain:
  rng = np.random.default_rng(cfg.seed)
  width_x = cfg.levels * cfg.tile_m + 2 * cfg.border_m
  width_y = cfg.cols * cfg.tile_m + 2 * cfg.border_m
  nx = int(round(width_x / cfg.res_m)) + 1
  ny = int(round(width_y / cfg.res_m)) + 1
  xs = np.arange(nx) * cfg.res_m
  ys = np.arange(ny) * cfg.res_m
  h = np.zeros((ny, nx), dtype=np.float32)
  half, plat = cfg.tile_m / 2, cfg.platform_m / 2

  for level in range(cfg.levels):
    difficulty = level / max(cfg.levels - 1, 1)
    slope = math.tan(math.radians(cfg.max_slope_deg * difficulty))
    rough = cfg.max_rough_m * difficulty
    x0 = cfg.border_m + level * cfg.tile_m
    ix = np.where((xs >= x0) & (xs < x0 + cfg.tile_m))[0]
    for col in range(cfg.cols):
      y0 = cfg.border_m + col * cfg.tile_m
      iy = np.where((ys >= y0) & (ys < y0 + cfg.tile_m))[0]
      dx = xs[ix][None, :] - (x0 + half)
      dy = ys[iy][:, None] - (y0 + half)
      d = np.maximum(np.abs(dx), np.abs(dy))  # square "distance" from tile centre
      on_platform = d <= plat
      kind = col % 3
      if kind == 0:
        tile = rng.uniform(-rough, rough, size=d.shape)
      else:
        ramp = slope * (half - np.maximum(d, plat))  # 0 at tile edge, highest at platform
        tile = (ramp if kind == 1 else -ramp) + rng.uniform(-1, 1, size=d.shape) * rough * cfg.slope_rough_frac
      level_at_platform = np.median(tile[on_platform]) if kind == 0 else (slope * (half - plat) * (1 if kind == 1 else -1))
      tile = np.where(on_platform, level_at_platform, tile)
      h[np.ix_(iy, ix)] = tile.astype(np.float32)
  return Terrain(cfg=cfg, heights=h, origin=(0.0, 0.0))


def add_to_spec(spec: mujoco.MjSpec, terrain: Terrain, name: str = "terrain") -> None:
  """Adds the heightfield asset and a geom named `name` (the feet contact sensor refers to it)."""
  h = terrain.heights
  hmin, hmax = float(h.min()), float(h.max())
  elev = max(hmax - hmin, 1e-3)
  ny, nx = h.shape
  rx = (nx - 1) * terrain.cfg.res_m / 2
  ry = (ny - 1) * terrain.cfg.res_m / 2
  spec.add_hfield(
      name=name,
      size=[rx, ry, elev, 1.0],
      nrow=ny,
      ncol=nx,
      userdata=((h - hmin) / elev).ravel().tolist(),
  )
  spec.worldbody.add_body(name=name).add_geom(
      name=name,
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=name,
      pos=[terrain.origin[0] + rx, terrain.origin[1] + ry, hmin],
  )


class TerrainLookup:
  """Ground height under batches of (x, y) points, on the training device."""

  def __init__(self, terrain: Terrain, device: torch.device | str):
    self.h = torch.as_tensor(terrain.heights, dtype=torch.float32, device=device)
    self.res = terrain.cfg.res_m
    self.x0, self.y0 = terrain.origin
    self.ny, self.nx = terrain.heights.shape

  def __call__(self, xy: torch.Tensor) -> torch.Tensor:
    ix = torch.round((xy[..., 0] - self.x0) / self.res).long().clamp(0, self.nx - 1)
    iy = torch.round((xy[..., 1] - self.y0) / self.res).long().clamp(0, self.ny - 1)
    return self.h[iy, ix]
