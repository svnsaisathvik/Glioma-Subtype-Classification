"""Tissue-patch extraction from one WSI into a single HDF5 file.

COORDINATE SYSTEM (used everywhere downstream)
  x, y  = top-left corner of the patch in LEVEL-0 pixel coordinates of the original .svs
  level = pyramid level the pixels were read from
  read_size = side length in pixels AT `level` that was read, then resized to patch_size
  To get the exact region back:
      openslide.OpenSlide(svs).read_region((x, y), level, (read_size, read_size))
  The region covers [x, x + read_size*downsample) x [y, y + read_size*downsample) in level-0 pixels.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import h5py
import numpy as np
import pandas as pd

from .tissue_segmentation import tissue_mask
from .wsi_reader import WSI

COORD_DOC = ("x,y = top-left corner in level-0 pixels of the original WSI; "
             "region = read_region((x,y), level, (read_size, read_size)) resized to patch_size")


def grid_coords(mask, scale, W, H, step0, min_ratio):
    """Non-overlapping grid in level-0 px; keep cells whose tissue fraction (from mask) >= min_ratio.
    scale = level-0 px per mask px."""
    ii = cv2.integral(mask.astype(np.uint8))  # (h+1, w+1)
    mh, mw = mask.shape
    xs = np.arange(0, W - step0 + 1, step0)
    ys = np.arange(0, H - step0 + 1, step0)
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    x0 = np.clip(np.floor(gx / scale).astype(int), 0, mw)
    x1 = np.clip(np.ceil((gx + step0) / scale).astype(int), 0, mw)
    y0 = np.clip(np.floor(gy / scale).astype(int), 0, mh)
    y1 = np.clip(np.ceil((gy + step0) / scale).astype(int), 0, mh)
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    tissue = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    ratio = tissue / area
    keep = ratio >= min_ratio
    return np.stack([gx[keep], gy[keep]], 1).astype(np.int64), ratio[keep].astype(np.float32)


def _small(img, max_side=2500):
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img, min(s, 1.0)


def extract_slide(svs_path, row, cfg, out_dir):
    pc, tc = cfg["patch"], cfg["tissue"]
    os.makedirs(out_dir, exist_ok=True)
    wsi = WSI(svs_path)
    W, H = wsi.dimensions

    level = wsi.pick_level(pc["target_mpp"], pc["mpp_tolerance"]) if pc["level"] == "auto" else int(pc["level"])
    lvl_mpp = wsi.level_mpp(level)
    ds = wsi.level_downsamples[level]
    read_size = int(round(pc["size"] * pc["target_mpp"] / lvl_mpp))
    step0 = int(round(read_size * ds))
    actual_mpp = lvl_mpp * read_size / pc["size"]

    # tissue mask
    low, scale = wsi.thumbnail_for_mpp(tc["mask_mpp"])
    mask_mpp = wsi.mpp * scale
    mask, thr = tissue_mask(low, mask_mpp, tc)
    coords, ratios = grid_coords(mask, scale, W, H, step0, pc["min_tissue_ratio"])

    # read, resize, JPEG-encode, write to HDF5
    h5_path = os.path.join(out_dir, "patches.h5")
    q = [int(cv2.IMWRITE_JPEG_QUALITY), int(pc["jpeg_quality"])]

    def work(xy):
        img = wsi.read_patch(int(xy[0]), int(xy[1]), level, read_size)
        if read_size != pc["size"]:
            img = cv2.resize(img, (pc["size"], pc["size"]), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), q)
        return np.frombuffer(buf, np.uint8)

    n = len(coords)
    with h5py.File(h5_path, "w") as f:
        imgs = f.create_dataset("imgs", (n,), dtype=h5py.vlen_dtype(np.uint8))
        f.create_dataset("coords", data=coords.astype(np.int32))
        f.create_dataset("tissue_ratio", data=ratios)
        a = f.attrs
        a.update(dict(slide_id=row.slide_id, patient_id=row.patient_id, case_id=row.case_id,
                      label=row.label, slide_type=row.slide_type, level=level, read_size=read_size,
                      downsample=ds, patch_size=pc["size"], target_mpp=pc["target_mpp"],
                      patch_mpp=actual_mpp, src_mpp=wsi.mpp, slide_width=W, slide_height=H,
                      jpeg_quality=pc["jpeg_quality"], image_encoding="jpeg_rgb", coord_system=COORD_DOC))
        chunk = 512
        with ThreadPoolExecutor(pc["num_workers"]) as ex:
            for s in range(0, n, chunk):
                for i, b in enumerate(ex.map(work, coords[s:s + chunk])):
                    imgs[s + i] = b

    # per-patch metadata table
    meta = pd.DataFrame(dict(
        patient_id=row.patient_id, case_id=row.case_id, slide_id=row.slide_id, label=row.label,
        patch_index=np.arange(n), x=coords[:, 0], y=coords[:, 1], level=level,
        read_size=read_size, downsample=ds, patch_width=pc["size"], patch_height=pc["size"],
        mpp=round(actual_mpp, 5), src_mpp=wsi.mpp, tissue_ratio=ratios.round(3), h5_file="patches.h5"))
    meta.insert(4, "patch_id", [f"{row.slide_id}__x{x}_y{y}" for x, y in coords])
    meta.to_csv(os.path.join(out_dir, "coords.csv"), index=False)

    # QC images
    thumb, s = _small(low)
    cv2.imwrite(os.path.join(out_dir, "thumbnail.png"), cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(out_dir, "tissue_mask.png"), _small(mask * 255)[0])
    grid = thumb.copy()
    f0 = s / scale  # level-0 px -> thumbnail px
    for x, y in coords:
        cv2.rectangle(grid, (int(x * f0), int(y * f0)), (int((x + step0) * f0), int((y + step0) * f0)),
                      (0, 170, 0), 1)
    cv2.imwrite(os.path.join(out_dir, "patch_grid.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    wsi.close()
    return dict(n_patches=n, src_mpp=wsi.mpp, objective=wsi.objective, level=level, read_size=read_size,
                patch_mpp=round(actual_mpp, 4), width=W, height=H, otsu_thr=thr,
                tissue_frac=round(float(mask.mean()), 3), h5_mb=round(os.path.getsize(h5_path) / 1024 ** 2, 1))
