"""Resumable Virchow2 feature extraction: NAS patches.h5 -> frozen Virchow2 -> features/<slide_id>.h5.

Row i of the output (features, coords, patch_index) is row i of patches.h5 and of coords.csv,
so every embedding keeps its level-0 (x, y) on the original WSI.

Usage (from D:/Sathvik/Sathvik/project, NAS password via env var):
    python -m virchow.extract_features --check --slides TCGA-WY-A85C TCGA-DU-A76L TCGA-06-0143-01Z-00-DX2
    python -m virchow.extract_features                 # all slides; skips ones already done
"""
import argparse
import logging
import os
import queue
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import h5py
import numpy as np
import pandas as pd
import timm
import torch
import yaml
from tqdm import tqdm

from utils.nas import NAS
from virchow.model import embed, load_virchow2

EMB_DOC = "concat(CLS token, mean of 256 patch tokens), register tokens excluded; Virchow2 model card recipe"


def gpu_report(log):
    if not torch.cuda.is_available():
        log.warning("CUDA not available -> running on CPU (very slow)")
        return torch.device("cpu")
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    log.info(f"GPU {p.name} | VRAM total {total / 2**30:.2f} GB, free {free / 2**30:.2f} GB | "
             f"torch {torch.__version__} CUDA {torch.version.cuda} | timm {timm.__version__}")
    return torch.device("cuda")


def find_batch_size(model, mean, std, dtype, device, max_bs, log):
    if device.type != "cuda":
        return 8
    bs, best = max_bs, None
    while bs >= 1:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            x = torch.zeros(bs, 224, 224, 3, dtype=torch.uint8, device=device)
            embed(model, x, mean, std, dtype)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            log.info(f"batch {bs}: OK, peak VRAM {peak:.2f} GB")
            best = bs
            break
        except torch.OutOfMemoryError:
            log.info(f"batch {bs}: out of memory")
            bs //= 2
    torch.cuda.empty_cache()
    if best is None:
        raise RuntimeError("even batch size 1 does not fit on the GPU")
    # leave headroom for fragmentation: use half of the largest size that fit, unless it is small
    return best if best <= 8 else best // 2


def decode(bufs):
    out = np.empty((len(bufs), 224, 224, 3), np.uint8)
    for i, b in enumerate(bufs):
        img = cv2.imdecode(b, cv2.IMREAD_COLOR)
        out[i] = img[..., ::-1]  # BGR -> RGB
    return out


def embed_slide(h5_path, model, mean, std, dtype, device, bs, n_threads, desc):
    with h5py.File(h5_path, "r") as f:
        bufs = f["imgs"][:]
        coords = f["coords"][:]
        tissue = f["tissue_ratio"][:]
        attrs = dict(f.attrs)
    n = len(bufs)
    feats = np.empty((n, 2560), np.float32)
    starts = list(range(0, n, bs))
    t0 = time.time()
    with ThreadPoolExecutor(n_threads) as ex, tqdm(total=n, desc=desc, unit="patch", leave=False) as bar:
        pending = deque()
        it = iter(starts)
        for s in it:  # keep a few decoded batches ahead of the GPU
            pending.append((s, ex.submit(decode, bufs[s:s + bs])))
            if len(pending) >= 4:
                break
        while pending:
            s, fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(decode, bufs[nxt:nxt + bs])))
            x = torch.from_numpy(fut.result()).to(device, non_blocking=True)
            feats[s:s + len(x)] = embed(model, x, mean, std, dtype).cpu().numpy()
            bar.update(len(x))
    secs = time.time() - t0
    return feats, coords, tissue, attrs, secs


def save_features(path, feats, coords, tissue, attrs, cfg, storage_dtype):
    with h5py.File(path, "w") as f:
        f.create_dataset("features", data=feats.astype(storage_dtype))
        f.create_dataset("coords", data=coords.astype(np.int32))
        f.create_dataset("patch_index", data=np.arange(len(coords), dtype=np.int32))
        f.create_dataset("tissue_ratio", data=tissue)
        f.attrs.update(attrs)
        f.attrs.update(dict(encoder=cfg["model"]["hf_id"], embedding=EMB_DOC, embedding_dim=feats.shape[1],
                            precision=cfg["model"]["precision"], storage_dtype=np.dtype(storage_dtype).name,
                            # str(): torch.__version__ is a str subclass that h5py cannot store
                            timm_version=str(timm.__version__), torch_version=str(torch.__version__),
                            normalization="ImageNet mean/std from model.pretrained_cfg; no stain normalization"))


def stats(feats):
    norms = np.linalg.norm(feats, axis=1)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(feats), min(len(feats), 500), replace=False)
    z = feats[idx] / np.linalg.norm(feats[idx], axis=1, keepdims=True)
    cos = z @ z.T
    off = cos[~np.eye(len(z), dtype=bool)]
    return dict(n=len(feats), dim=feats.shape[1], nan=int(np.isnan(feats).sum()), inf=int(np.isinf(feats).sum()),
                mean=float(feats.mean()), std=float(feats.std()), absmax=float(np.abs(feats).max()),
                norm_mean=float(norms.mean()), norm_std=float(norms.std()),
                dead_dims=int((feats.std(0) < 1e-6).sum()), mean_pair_cos=float(off.mean()),
                fp16_rel_err=float(np.abs(feats - feats.astype(np.float16).astype(np.float32)).max() /
                                   max(np.abs(feats).max(), 1e-6)))


def fp32_reference_check(cfg, h5_path, gpu_feats, log, k=8):
    """Recompute k embeddings with fp32 weights on CPU and compare to the fp16 GPU result."""
    model32, dt32, mean32, std32 = load_virchow2(cfg["model"]["hf_id"], cfg["local"]["env_file"],
                                                 cfg["local"]["hf_cache"], torch.device("cpu"), "fp32")
    with h5py.File(h5_path, "r") as f:
        x = decode(f["imgs"][:k])
    ref = embed(model32, torch.from_numpy(x), mean32, std32, dt32).numpy()
    del model32
    a, b = gpu_feats[:k], ref
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    log.info(f"fp16-GPU vs fp32-CPU on {k} patches: cosine min {cos.min():.5f} mean {cos.mean():.5f} | "
             f"max abs diff {np.abs(a - b).max():.4f}")
    return float(cos.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/features.yaml")
    ap.add_argument("--slides", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--check", action="store_true", help="sanity-check mode: extra stats + fp32 reference")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    L = cfg["local"]
    for d in (L["tmp_dir"], L["features_dir"]):
        os.makedirs(d, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(L["features_dir"], "extract.log")),
                                  logging.StreamHandler()])
    for noisy in ("smbprotocol", "smbclient", "spnego", "httpx", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    log = logging.getLogger()

    device = gpu_report(log)
    model, dtype, mean, std = load_virchow2(cfg["model"]["hf_id"], L["env_file"], L["hf_cache"], device,
                                            cfg["model"]["precision"])
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Virchow2 loaded: {n_params / 1e6:.0f}M params, trainable {n_train}, training mode {model.training}, "
             f"dtype {dtype} | preprocessing: {model.pretrained_cfg['input_size']} "
             f"mean {model.pretrained_cfg['mean']} std {model.pretrained_cfg['std']}")
    with torch.inference_mode():
        x = torch.zeros(1, 3, 224, 224, device=device, dtype=dtype)
        tok = model(x).shape
    log.info(f"raw output tokens {tuple(tok)} -> embedding dim {2 * tok[-1]}")
    assert n_train == 0 and not model.training and tok[1] == 261, "unexpected Virchow2 setup"

    bs = cfg["model"]["batch_size"]
    if bs == "auto":
        bs = find_batch_size(model, mean, std, dtype, device, cfg["model"]["max_batch_size"], log)
    log.info(f"using batch size {bs}")

    nas = NAS(cfg["nas"])
    out_root = cfg["nas"]["output_dir"]
    nas.makedirs(out_root)
    pm = pd.read_csv(L["patch_manifest"])
    sub = pd.read_csv(L["subset_csv"])
    slides = pm[(pm.status == "done") & pm.slide_id.isin(sub.slide_id)].sort_values("slide_id")
    man_path = os.path.join(L["features_dir"], "manifest.csv")
    man = slides[["slide_id", "patient_id", "case_id", "label", "label_name", "n_patches"]].copy()
    man["status"] = "pending"
    if os.path.exists(man_path):
        old = pd.read_csv(man_path)
        keep = ["slide_id"] + [c for c in old.columns if c not in man.columns or c == "status"]
        man = man.drop(columns="status").merge(old[keep], on="slide_id", how="left")
        man["status"] = man.status.fillna("pending")
    todo = man
    if args.slides:
        todo = todo[todo.slide_id.map(lambda s: any(s.startswith(p) for p in args.slides))]
    if not args.redo:
        todo = todo[todo.status != "done"]
    if args.limit:
        todo = todo.head(args.limit)
    if args.check:  # smallest first so any problem surfaces quickly
        todo = todo.sort_values("n_patches")
    log.info(f"to process: {len(todo)} slides, {int(todo.n_patches.sum()):,} patches")

    q = queue.Queue(maxsize=1)

    def downloader():
        for r in todo.itertuples():
            local = os.path.join(L["tmp_dir"], f"{r.slide_id}.patches.h5")
            try:
                nas.download(f"{cfg['nas']['patches_dir']}/{r.slide_id}/patches.h5", local)
                q.put((r, local, None))
            except Exception as e:  # noqa: BLE001
                q.put((r, local, e))
        q.put(None)

    threading.Thread(target=downloader, daemon=True).start()
    storage_dtype = np.float16 if cfg["model"]["storage_dtype"] == "float16" else np.float32
    did_ref = False
    while (item := q.get()) is not None:
        r, local, err = item
        i = man.index[man.slide_id == r.slide_id][0]
        try:
            if err:
                raise err
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            feats, coords, tissue, attrs, secs = embed_slide(local, model, mean, std, dtype, device, bs,
                                                             cfg["model"]["decode_threads"], r.slide_id[:23])
            if args.check and device.type == "cuda":
                util = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                       "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            st = stats(feats)
            if st["nan"] or st["inf"] or st["dead_dims"] == st["dim"]:
                raise ValueError(f"bad embeddings: {st}")
            out = os.path.join(L["features_dir"], f"{r.slide_id}.h5")
            save_features(out, feats, coords, tissue, attrs, cfg, storage_dtype)
            nas.upload(out, f"{out_root}/{r.slide_id}.h5")
            peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
            man.loc[i, ["status", "error", "seconds", "patches_per_s", "peak_vram_gb", "feat_mb"]] = [
                "done", "", round(secs), round(st["n"] / secs, 1), round(peak, 2),
                round(os.path.getsize(out) / 2**20, 1)]
            log.info(f"done {r.slide_id[:23]} {r.label} | {st['n']} patches x {st['dim']} | "
                     f"{st['n'] / secs:.1f} patch/s | peak VRAM {peak:.2f} GB")
            if args.check:
                log.info("  stats: " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                                 for k, v in st.items()))
                if device.type == "cuda":
                    log.info(f"  nvidia-smi right after slide (util %, mem): {util}")
                if not did_ref:
                    fp32_reference_check(cfg, local, feats, log)
                    did_ref = True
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
                log.warning(f"could not upload manifest ({type(e).__name__})")
    log.info(f"finished: {man.status.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
