import os, time, json, statistics, platform, subprocess, psutil, pandas as pd
import os, pathlib, tempfile

os.environ.setdefault("PYTORCH_SHARING_STRATEGY", "file_system")  # avoid /dev/shmos.environ.setdefault("TMPDIR", "/home/vitor/tmp")
os.environ.setdefault("TEMP", "/home/vitor/tmp")
os.environ.setdefault("TMP", "/home/vitor/tmp")
pathlib.Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

# Make Python’s tempfile use it as well
tempfile.tempdir = os.environ["TMPDIR"]

from ultralytics import YOLO
import torch

MODEL_WEIGHTS = "https://huggingface.co/mshamrai/yolov8s-visdrone/resolve/main/best.pt"  # pesos VisDrone
DATA = "VisDrone.yaml"
IMGSZ = 960
BATCH = 1
WORKERS = 0
WARMUP_ITERS = 50
TIMED_ITERS = 500                 # aumenta para maior rigor
PRECISION = "fp16"                # "fp32" ou "fp16"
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

def main():
    run_id = time.strftime("%Y%m%d-%H%M%S")
    outdir = f"runs/bench-{run_id}"
    os.makedirs(outdir, exist_ok=True)

    # Carregar modelo
    model = YOLO(MODEL_WEIGHTS)

    # Precisão
    if PRECISION == "fp16" and torch.cuda.is_available():
        model = model.to("cuda")
        torch.set_float32_matmul_precision("high")
        autocast = torch.cuda.amp.autocast
    else:
        autocast = None

    # -------- A) Avaliação (mAP) no split de validação --------
    metrics = model.val(data=DATA, imgsz=IMGSZ, batch=BATCH, device=0 if torch.cuda.is_available() else "cpu", verbose=False)
    acc = {
        "map50": float(metrics.results_dict.get("metrics/mAP50(B)", 0.0)),
        "map5095": float(metrics.results_dict.get("metrics/mAP50-95(B)", 0.0)),
        "precision": float(metrics.results_dict.get("metrics/precision(B)", 0.0)),
        "recall": float(metrics.results_dict.get("metrics/recall(B)", 0.0)),
    }

    # -------- B) Benchmark de inferência (tempo) --------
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