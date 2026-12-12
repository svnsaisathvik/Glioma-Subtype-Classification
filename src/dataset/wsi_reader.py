"""Thin wrapper over OpenSlide that exposes MPP and level selection."""
import numpy as np
import openslide


class WSI:
    def __init__(self, path):
        self.path = path
        self.slide = openslide.OpenSlide(path)
        p = self.slide.properties
        mpp = p.get(openslide.PROPERTY_NAME_MPP_X) or p.get("aperio.MPP")
        if mpp is None:
            raise ValueError("slide has no MPP metadata")
        self.mpp = float(mpp)
        self.objective = p.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
        self.dimensions = self.slide.dimensions                      # level-0 (width, height)
        self.level_downsamples = list(self.slide.level_downsamples)
        self.level_dimensions = list(self.slide.level_dimensions)

    def level_mpp(self, level):
        return self.mpp * self.level_downsamples[level]

    def pick_level(self, target_mpp, tol=0.15):
        """Finest level whose mpp is not coarser than target_mpp*(1+tol); level 0 if none qualify."""
        ok = [l for l in range(len(self.level_downsamples)) if self.level_mpp(l) <= target_mpp * (1 + tol)]
        return max(ok) if ok else 0

    def read_level(self, level):
        """Whole level as RGB uint8 (only used for small, low-resolution levels)."""
        w, h = self.level_dimensions[level]
        return np.asarray(self.slide.read_region((0, 0), level, (w, h)).convert("RGB"))

    def thumbnail_for_mpp(self, mpp, max_side=12000):
        """Image at roughly `mpp` um/px. Returns (rgb, scale) where scale = level-0 px per image px."""
        ds = mpp / self.mpp
        level = self.slide.get_best_level_for_downsample(ds)
        w, h = self.level_dimensions[level]
        if max(w, h) <= max_side:
            return self.read_level(level), self.level_downsamples[level]
        W, H = self.dimensions
        size = (int(W / ds), int(H / ds))
        img = np.asarray(self.slide.get_thumbnail(size).convert("RGB"))
        return img, W / img.shape[1]

    def read_patch(self, x, y, level, size):
        """x, y in LEVEL-0 pixels (top-left); size in pixels AT `level`."""
        return np.asarray(self.slide.read_region((x, y), level, (size, size)).convert("RGB"))

    def close(self):
        self.slide.close()
