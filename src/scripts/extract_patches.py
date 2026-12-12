"""Resumable patch extraction: NAS slide -> local temp -> patches.h5 + metadata -> NAS.

Usage (password via env var, never on disk):
    $env:NAS_PW = "..."                                   # PowerShell
    python scripts/extract_patches.py --dry-run           # just print the dataset summary
    python scripts/extract_patches.py --slides TCGA-02-0026-01Z-00-DX1 TCGA-06-0143-01Z-00-DX3
    python scripts/extract_patches.py                     # all selected slides; skips ones already done
"""
import argparse
import logging
import os
import queue
import shutil
import sys
import threading
import time

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.metadata import build_slide_table, select_subset  # noqa: E402
from dataset.patch_extractor import extract_slide  # noqa: E402
from utils.nas import NAS  # noqa: E402

OUT_FILES = ["patches.h5", "coords.csv", "thumbnail.png", "tissue_mask.png", "patch_grid.png"]


def summarize(df, log):
    log.info(f"slides {len(df)} | patients {df.patient_id.nunique()} | cases {df.case_id.nunique()}")
    g = df.groupby(["label", "label_name"]).agg(slides=("slide_id", "count"), patients=("patient_id", "nunique"))
    log.info("\n" + g.to_string())
    log.info(f"slides per patient: {df.groupby('patient_id').size().value_counts().sort_index().to_dict()}")
    log.info(f"total size {df.bytes.sum() / 1024 ** 3:.1f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "patch_extraction.yaml"))
    ap.add_argument("--slides", nargs="*", help="slide_id prefixes to process (default: all)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-gb", type=float, help="select whole patients, class-balanced, up to this many GB of slides")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--redo", action="store_true", help="reprocess slides even if marked done")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    work = cfg["local"]["work_dir"]
    tmp = cfg["local"]["tmp_dir"]
    os.makedirs(work, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(work, "extract.log")), logging.StreamHandler()])
    log = logging.getLogger()
    for noisy in ("smbprotocol", "smbclient", "spnego"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    nas = NAS(cfg["nas"])
    out_root = cfg["nas"]["output_dir"]
    files = nas.listdir_sizes(cfg["nas"]["slides_dir"])
    df, missing = build_slide_table(cfg["data"]["labels_csv"], files, cfg["data"]["slide_types"],
                                    cfg["data"]["label_names"])
    if missing:
        log.info(f"{len(missing)} labelled slides not found on NAS (skipped): {missing}")
    if args.max_gb:
        df = select_subset(df, args.max_gb)
        sub_csv = os.path.join(work, f"subset_{args.max_gb:g}gb.csv")
        df.to_csv(sub_csv, index=False)
        log.info(f"subset (<= {args.max_gb:g} GB, whole patients, class-balanced) saved to {sub_csv}")
    summarize(df, log)
    if args.dry_run:
        return

    # manifest: one row per slide, status pending/done/failed
    man_path = os.path.join(work, "manifest.csv")
    man = df.drop(columns=["file"]).copy()
    man["status"] = "pending"
    if os.path.exists(man_path):
        old = pd.read_csv(man_path)
        keep = ["slide_id"] + [c for c in old.columns if c not in man.columns or c == "status"]
        man = man.drop(columns="status").merge(old[keep], on="slide_id", how="left")
        man["status"] = man.status.fillna("pending")
    man.to_csv(man_path, index=False)

    nas.makedirs(out_root)
    nas.upload(args.config, f"{out_root}/config.yaml")
    if args.max_gb:
        nas.upload(sub_csv, f"{out_root}/{os.path.basename(sub_csv)}")

    todo = df
    if args.slides:
        todo = df[df.slide_id.map(lambda s: any(s.startswith(p) for p in args.slides))]
    if not args.redo:
        done = set(man.loc[man.status == "done", "slide_id"])
        todo = todo[~todo.slide_id.isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    log.info(f"to process: {len(todo)} slides")

    # background downloader keeps one slide ahead
    q = queue.Queue(maxsize=1)

    def downloader():
        for r in todo.itertuples():
            local = os.path.join(tmp, r.file)
            try:
                if not (os.path.exists(local) and os.path.getsize(local) == r.bytes):
                    speed = nas.download(f"{cfg['nas']['slides_dir']}/{r.file}", local)
                    log.info(f"downloaded {r.slide_id[:23]} {r.bytes / 1024 ** 2:.0f} MB @ {speed:.1f} MB/s")
                q.put((r, local, None))
            except Exception as e:  # noqa: BLE001
                q.put((r, local, e))
        q.put(None)

    threading.Thread(target=downloader, daemon=True).start()

    while True:
        item = q.get()
        if item is None:
            break
        r, local, err = item
        i = man.index[man.slide_id == r.slide_id][0]
        t0 = time.time()
        try:
            if err:
                raise err
            out_dir = os.path.join(work, r.slide_id)
            stats = extract_slide(local, r, cfg, out_dir)
            nas.makedirs(f"{out_root}/{r.slide_id}")
            for fn in OUT_FILES:
                nas.upload(os.path.join(out_dir, fn), f"{out_root}/{r.slide_id}/{fn}")
            os.remove(os.path.join(out_dir, "patches.h5"))  # keep the small QC files locally
            for k, v in stats.items():
                man.loc[i, k] = v
            man.loc[i, ["status", "error"]] = ["done", ""]
            log.info(f"done {r.slide_id[:23]} {r.label} | {stats['n_patches']} patches | "
                     f"src mpp {stats['src_mpp']:.3f} -> {stats['patch_mpp']} | h5 {stats['h5_mb']} MB | "
                     f"{time.time() - t0:.0f}s")
        except Exception as e:  # noqa: BLE001
            man.loc[i, ["status", "error"]] = ["failed", repr(e)[:300]]
            log.exception(f"FAILED {r.slide_id}")
        finally:
            if os.path.exists(local):
                os.remove(local)
            man.to_csv(man_path, index=False)
            try:
                nas.upload(man_path, f"{out_root}/manifest.csv")
            except Exception as e:  # noqa: BLE001
                log.warning(f"could not upload manifest ({type(e).__name__}); will retry next slide")

    log.info(f"finished: {man.status.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
