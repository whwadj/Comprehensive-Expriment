"""特征离线提取。只跑 ORB、SIFT 时不依赖 PyTorch 和 Transformers。"""
import argparse
import csv
import gc
import hashlib
import json
import platform
import sys
import threading
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import PIL
import psutil
from PIL import Image, ImageOps


LOCAL = {"orb": (32, np.uint8), "sift": (128, np.float32)}
# 与 E6 一致的权重，固定 Hugging Face 提交以便离线复现。
DEEP = {
    "resnet18": ("IMAGENET1K_V1", "resnet18-f37072fd.pth", 32),
    "dinov2": ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056", 16),
    "clip": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", 16),
}
MAX_POINTS = 800
SEED = 2026


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rgb(path):
    """先按目标尺寸降低大图 JPEG 解码开销。输出按 EXIF 转正，长边至多 960。"""
    with Image.open(path) as im:
        scale = min(1.0, 960 / max(im.size))
        size = tuple(max(1, round(x * scale)) for x in im.size)
        im.draft("RGB", size)
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((960, 960), Image.Resampling.LANCZOS)
        return np.asarray(im)


def local_features(rgb, method):
    """沿用 E3 的 OpenCV 检测器。按响应强度降序，显式裁去边界处并列的多余关键点。"""
    dim, dtype = LOCAL[method]
    detector = (cv2.ORB_create(nfeatures=MAX_POINTS, WTA_K=2)
                if method == "orb" else cv2.SIFT_create(nfeatures=MAX_POINTS))
    kps, desc = detector.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    if not kps:
        return np.empty((0, 2), np.float32), np.empty((0, dim), dtype)
    order = sorted(range(len(kps)), key=lambda i: -kps[i].response)[:MAX_POINTS]
    return np.array([kps[i].pt for i in order], np.float32), desc[order]


def letterbox(rgb):
    im = Image.fromarray(rgb)
    w, h = (max(1, round(v * 224 / max(im.size))) for v in im.size)
    x, y = (224 - w) // 2, (224 - h) // 2
    canvas = Image.new("RGB", (224, 224), (128, 128, 128))
    canvas.paste(im.resize((w, h), Image.Resampling.BICUBIC), (x, y))
    # 16×16 小块按中心是否在原图中标记。平铺顺序与 DINOv2 相同。
    centers = np.arange(7, 224, 14)
    valid = np.outer((centers >= y) & (centers < y + h), (centers >= x) & (centers < x + w))
    return np.asarray(canvas), valid.ravel()


def model_for(method, offline):
    import torch
    name, revision, _ = DEEP[method]
    if method == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18
        path = Path(torch.hub.get_dir()) / "checkpoints" / revision
        if offline and not path.is_file():
            raise FileNotFoundError(f"缺少 {path}")
        net = resnet18(weights=ResNet18_Weights[name])
        net.fc = torch.nn.Identity()
    else:
        from transformers import AutoModel, CLIPVisionModelWithProjection
        cls = AutoModel if method == "dinov2" else CLIPVisionModelWithProjection
        net = cls.from_pretrained(name, revision=revision, local_files_only=offline)
    net = net.float().eval().requires_grad_(False)
    digest = hashlib.sha256()
    for key, value in net.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return net, digest.hexdigest()


def forward(net, method, device, paths):
    import torch
    from torch.nn.functional import normalize
    images, masks = zip(*(letterbox(load_rgb(p)) for p in paths))
    x = torch.as_tensor(np.stack(images), device=device).permute(0, 3, 1, 2).float() / 255
    mean, std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if method == "clip":
        mean = [0.48145466, 0.4578275, 0.40821073]
        std = [0.26862954, 0.26130258, 0.27577711]
    x = (x - x.new_tensor(mean)[:, None, None]) / x.new_tensor(std)[:, None, None]
    with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        out = net(x) if method == "resnet18" else net(pixel_values=x)
    result = {}
    if method == "dinov2":
        features = out.last_hidden_state[:, 0]
        patches = out.last_hidden_state[:, 1:].float()
        result["patchmask"] = np.stack(masks)
        mask = torch.as_tensor(result["patchmask"], device=device).unsqueeze(-1)
        pooled = (patches * mask).sum(1) / mask.sum(1).clamp_min(1)
        result["patchmean"] = normalize(pooled, dim=-1).cpu().numpy()
        result["patches"] = normalize(patches, dim=-1).half().cpu().numpy()
    else:
        features = out.image_embeds if method == "clip" else out
    result["features"] = normalize(features.float(), dim=-1).cpu().numpy()
    for key in ("features", "patchmean"):
        if key in result and not np.allclose(np.linalg.norm(result[key], axis=1), 1, atol=1e-5):
            raise ValueError(f"{method} {key} 归一化失败，检查 {paths[0]} 起的这一批图像。")
    return result


def measure(paths, method, meta, net=None):
    """一次预热后计时，包含解码、预处理与输出写入 CPU 数组，不含模型加载、序列化。"""
    device, batch = meta["device"], meta["batch_size"]
    n = len(paths)
    gpu = device == "cuda"
    if method in LOCAL:
        local_features(load_rgb(paths[0]), method)
        dim, dtype = LOCAL[method]
        arrays = dict(xy=np.zeros((n, MAX_POINTS, 2), np.float32),
                      desc=np.zeros((n, MAX_POINTS, dim), dtype), counts=np.zeros(n, np.int32))
    else:
        import torch
        warm = forward(net, method, device, paths[:batch])
        arrays = {k: np.empty((n, *v.shape[1:]), v.dtype) for k, v in warm.items()}
        del warm
    process = psutil.Process()
    done = threading.Event()
    peak = process.memory_info().rss

    def sample_rss():
        nonlocal peak
        while not done.wait(0.01):
            peak = max(peak, process.memory_info().rss)

    sampler = threading.Thread(target=sample_rss, daemon=True)
    sampler.start()
    try:
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        if method in LOCAL:
            for i, path in enumerate(paths):
                xy, desc = local_features(load_rgb(path), method)
                arrays["xy"][i, :len(xy)] = xy
                arrays["desc"][i, :len(xy)] = desc
                arrays["counts"][i] = len(xy)
        else:
            for i in range(0, n, batch):
                values = forward(net, method, device, paths[i:i + batch])
                for k, v in values.items():
                    arrays[k][i:i + batch] = v
        if gpu:
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
    finally:
        done.set()
        sampler.join()
    meta.update(images=n, elapsed_s=elapsed, ms_per_image=elapsed * 1000 / n,
                rss_peak_mib=max(peak, process.memory_info().rss) / 2**20,
                gpu_peak_mib=torch.cuda.max_memory_allocated() / 2**20 if gpu else 0,
                gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if gpu else 0)
    return arrays


def run_one(method, args, paths, ids, manifest_sha256):
    cache = args.root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    path, log = cache / f"{method}.npz", cache / f"{method}.json"
    meta = dict(method=method, manifest_sha256=manifest_sha256, source_sha256=sha256(Path(__file__)),
                python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__,
                opencv=cv2.__version__, cv_threads=cv2.getNumThreads(), seed=SEED,
                device="cpu", batch_size=1, max_points=MAX_POINTS)
    net = None
    if method in DEEP:
        import torch
        from importlib.metadata import version
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        net, weight_hash = model_for(method, args.offline)
        meta.update(device=device, torch=torch.__version__, cuda=torch.version.cuda,
                    torchvision=version("torchvision") if method == "resnet18" else None,
                    transformers=version("transformers") if method != "resnet18" else None,
                    gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                    amp=device == "cuda", batch_size=args.batch_size or DEEP[method][2],
                    weights=DEEP[method][:2], weights_sha256=weight_hash)
    fingerprint = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    if not args.force and path.is_file() and log.is_file():
        old = json.loads(log.read_text(encoding="utf-8"))
        if old["fingerprint"] == fingerprint and old["npz_sha256"] == sha256(path):
            print(f"{method} 缓存有效，跳过。")
            return
    if net is None:
        arrays = measure(paths, method, meta)
    else:
        net.to(device)
        with torch.inference_mode():
            while True:
                try:
                    arrays = measure(paths, method, meta, net)
                    break
                except torch.cuda.OutOfMemoryError:
                    if meta["batch_size"] == 1:
                        raise
                    meta["batch_size"] //= 2
                    print(f"显存不足，{method} 从头重跑，批量改为 {meta['batch_size']}。")
                gc.collect()
                torch.cuda.empty_cache()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, manifest_sha256=manifest_sha256, fingerprint=fingerprint, **arrays)
    tmp.replace(path)
    meta.update(fingerprint=fingerprint, npz_sha256=sha256(path), command=sys.argv)
    log.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{path}  {meta['ms_per_image']:.2f} ms/图，显存峰值 {meta['gpu_peak_mib']:.1f} MiB，"
          f"进程 RSS 采样峰值 {meta['rss_peak_mib']:.1f} MiB。", flush=True)


def main():
    methods = [*LOCAL, *DEEP]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/main"))
    p.add_argument("--methods", nargs="+", choices=methods, default=methods)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, help="覆盖深度网络批量")
    p.add_argument("--offline", action="store_true", help="只使用本地权重")
    p.add_argument("--force", action="store_true", help="强制重建所选方法的缓存")
    args = p.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        p.error("批量必须大于 0")
    manifest = args.root / "metadata.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = np.array([r["id"] for r in rows])
    if not rows or len(set(ids)) != len(rows):
        p.error("清单为空或 ID 重复")
    paths = [args.root / r["path"] for r in rows]
    for path, row in zip(paths, rows):
        if sha256(path) != row["sha256"]:
            p.error(f"原图校验失败，请核实并重建清单。文件 {path}")
    cv2.setNumThreads(4)
    cv2.setRNGSeed(SEED)
    digest = sha256(manifest)
    for method in args.methods:
        run_one(method, args, paths, ids, digest)
        gc.collect()
        if method in DEEP:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
