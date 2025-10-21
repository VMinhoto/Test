import os, time, json, statistics, platform, subprocess, psutil, pandas as pd, pathlib, tempfile, yaml, glob
os.environ.setdefault("PYTORCH_SHARING_STRATEGY", "file_system")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TMPDIR", os.path.expanduser("~/tmp"))
os.environ.setdefault("TEMP", os.environ["TMPDIR"])
os.environ.setdefault("TMP", os.environ["TMPDIR"])
pathlib.Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
tempfile.tempdir = os.environ["TMPDIR"]

from ultralytics import YOLO
import torch
import cv2
import numpy as np

# -------------------- Config --------------------
MODEL_WEIGHTS = os.getenv("MODEL", "https://huggingface.co/mshamrai/yolov8s-visdrone/resolve/main/best.pt")
DATA = os.getenv("DATA", "VisDrone.yaml")
IMGSZ = int(os.getenv("IMGSZ", "960"))
BATCH = int(os.getenv("BATCH", "4"))     # for accuracy .val()
WARMUP_ITERS = int(os.getenv("WARMUP", "20"))
TIMED_ITERS = int(os.getenv("ITERS", "200"))
PRECISION = os.getenv("PRECISION", "fp16")  # "fp16" or "fp32"
WORKERS = int(os.getenv("WORKERS", "0"))
DEVICE = 0 if torch.cuda.is_available() else "cpu"

def sysinfo():
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_count": torch.cuda.device_count(),
        "cpu": platform.processor(),
        "ram_gb": round(psutil.virtual_memory().total/1e9, 2),
        "platform": platform.platform(),
        "pytorch_sharing_strategy": os.environ.get("PYTORCH_SHARING_STRATEGY"),
        "tmpdir": os.environ.get("TMPDIR"),
    }
    try:
        smi = subprocess.check_output(
            ["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],
            text=True
        ).strip()
        info["nvidia_smi"] = smi
    except Exception:
        info["nvidia_smi"] = None
    return info

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def resolve_val_images(data_yaml):
    base = pathlib.Path(data_yaml.get("path", "."))
    val_rel = pathlib.Path(data_yaml["val"])
    # if val is relative, join to base; else assume absolute
    val_dir = val_rel if val_rel.is_absolute() else (base / val_rel)
    # typical image extensions
    exts = ("*.jpg","*.jpeg","*.png","*.bmp","*.tif","*.tiff","*.webp")
    files = []
    for e in exts:
        files.extend(glob.glob(str(val_dir / e)))
    if not files:
        raise FileNotFoundError(f"No images found in {val_dir}. Check visdrone.yaml paths.")
    return files

def imread_rgb(path, size=None):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    if size is not None:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img  # ndarray HxWx3 uint8

def main():
    run_id = time.strftime("%Y%m%d-%H%M%S")
    outdir = f"runs/bench-{run_id}"
    os.makedirs(outdir, exist_ok=True)

    # Load model
    model = YOLO(MODEL_WEIGHTS)
    use_half = (PRECISION.lower() == "fp16") and torch.cuda.is_available()
    if torch.cuda.is_available():
        model.to("cuda")
        torch.set_float32_matmul_precision("high")

    # Parse dataset yaml, get val image list
    data_yaml = load_yaml(DATA)
    val_images = resolve_val_images(data_yaml)

    # ---------------- A) Accuracy via .val() (safe settings) ----------------
    metrics = model.val(
        data=DATA,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,   # 0
        rect=False,
        half=use_half,
        save_json=False,
        verbose=False
    )
    acc = {
        "map50": float(metrics.results_dict.get("metrics/mAP50(B)", 0.0)),
        "map5095": float(metrics.results_dict.get("metrics/mAP50-95(B)", 0.0)),
        "precision": float(metrics.results_dict.get("metrics/precision(B)", 0.0)),
        "recall": float(metrics.results_dict.get("metrics/recall(B)", 0.0)),
    }

    # ---------------- B) Timed inference on raw images ----------------
    # Warmup
    for i, p in enumerate(val_images):
        if i >= WARMUP_ITERS: break
        img = imread_rgb(p, size=IMGSZ)
        _ = model.predict(source=img, imgsz=IMGSZ, device=DEVICE, verbose=False, half=use_half)

    # Timed
    times = []
    count = 0
    for p in val_images:
        if count >= TIMED_ITERS: break
        img = imread_rgb(p, size=IMGSZ)
        t0 = time.perf_counter()
        _ = model.predict(source=img, imgsz=IMGSZ, device=DEVICE, verbose=False, half=use_half)
        times.append((time.perf_counter() - t0) * 1000.0)  # ms
        count += 1

    if not times:
        raise RuntimeError("No timing samples collected. Check DATA paths and images in val split.")

    lat = {
        "latency_ms_p50": statistics.median(times),
        "latency_ms_p90": statistics.quantiles(times, n=10)[8],
        "latency_ms_p99": statistics.quantiles(times, n=100)[98] if len(times) >= 100 else max(times),
        "throughput_imgs_per_s": 1000.0 / (sum(times) / len(times)),
        "timed_iters": len(times)
    }

    # Save
    bundle = {
        "run_id": run_id,
        "settings": {
            "imgsz": IMGSZ, "batch": BATCH, "precision": PRECISION, "weights": MODEL_WEIGHTS,
            "workers": WORKERS
        },
        "system": sysinfo(),
        "accuracy": acc,
        "latency": lat,
    }
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump(bundle, f, indent=2)

    pd.DataFrame([{
        **bundle["system"], **bundle["settings"], **bundle["accuracy"], **bundle["latency"], "run_id": run_id
    }]).to_csv(os.path.join(outdir, "results.csv"), index=False)

    print(json.dumps(bundle, indent=2))

if __name__ == "__main__":
    main()
