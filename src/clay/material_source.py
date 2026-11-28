"""Store the decoded TRELLIS.2 material field before atlas projection."""

import json
from dataclasses import dataclass

import numpy as np

FORMAT = "clay.trellis2.material.v1"
FRAME = "trellis2_xyz"
CHANNEL_WIDTH = {"base_color": 3, "metallic": 1, "roughness": 1, "alpha": 1}


@dataclass(frozen=True)
class MaterialSource:
    coords: np.ndarray
    attrs: np.ndarray
    aabb: np.ndarray
    voxel_size: np.ndarray
    grid_size: tuple[int, int, int]
    layout: dict[str, slice]

    def _metadata(self):
        if (not len(self.coords) or self.coords.shape != (len(self.coords), 3)
                or self.coords.dtype.kind not in "iu" or self.attrs.ndim != 2
                or len(self.attrs) != len(self.coords) or self.attrs.dtype.kind != "f"
                or not np.isfinite(self.attrs).all()):
            raise ValueError("Invalid TRELLIS.2 sparse material samples")
        if (len(self.grid_size) != 3 or not all(0 < n < 2**31 for n in self.grid_size)
                or self.coords.min() < 0 or np.any(self.coords.max(axis=0) >= self.grid_size)
                or self.aabb.shape != (2, 3) or not np.isfinite(self.aabb).all()
                or self.voxel_size.shape != (3,) or not np.isfinite(self.voxel_size).all()
                or np.any(self.voxel_size <= 0)
                or not np.allclose(self.aabb[1] - self.aabb[0], self.voxel_size * self.grid_size)
                or self.layout.keys() != CHANNEL_WIDTH.keys()):
            raise ValueError("Invalid TRELLIS.2 sparse material field")
        intervals = {}
        for name, width in CHANNEL_WIDTH.items():
            channel = self.layout[name]
            if (type(channel.start) is not int or type(channel.stop) is not int
                    or channel.step not in (None, 1) or channel.start < 0
                    or channel.stop - channel.start != width or channel.stop > self.attrs.shape[1]):
                raise ValueError(f"Invalid material channel layout for {name}")
            intervals[name] = [channel.start, channel.stop]
        occupied = {i for start, stop in intervals.values() for i in range(start, stop)}
        if len(occupied) != sum(CHANNEL_WIDTH.values()):
            raise ValueError("Overlapping material channels")
        return {
            "format": FORMAT, "frame": FRAME, "grid_size": self.grid_size, "channels": intervals,
        }

    def save(self, path):
        metadata = json.dumps(self._metadata(), separators=(",", ":")).encode()
        np.savez(path, metadata=np.frombuffer(metadata, dtype=np.uint8),
                 coords=self.coords.astype("<i4", copy=False), attrs=self.attrs,
                 aabb=self.aabb, voxel_size=self.voxel_size)

    @classmethod
    def load(cls, path):
        """Restore the arrays and channel slices consumed by the projection stage."""
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].tobytes())
            if metadata.get("format") != FORMAT or metadata.get("frame") != FRAME:
                raise ValueError("Unsupported Clay material source format or frame")
            field = cls(archive["coords"], archive["attrs"], archive["aabb"], archive["voxel_size"],
                        tuple(metadata["grid_size"]),
                        {name: slice(*interval) for name, interval in metadata["channels"].items()})
            field._metadata()
            return field
