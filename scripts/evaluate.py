"""用同一批特征完成 B 检索和 C 已知场景异常识别。不读取原片，不训练。"""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil

METHODS = ["orb", "sift", "resnet18", "dinov2", "clip"]
SEED, CAP, RATIO, K = 2026, 256, 0.75, 3


def local_score(matcher, q, g):
    if not len(q) or len(g) < 2:
        return 0.0
    # 单向 Lowe 检验。同一图库描述子只能贡献一次。
    kept = {a.trainIdx for a, b in matcher.knnMatch(q, g, k=2)
            if a.distance < RATIO * b.distance}
    return len(kept) / np.sqrt(len(q) * len(g))


def anomaly(sim):
    return 1.0 - float(np.sort(sim)[-K:].mean(dtype=np.float64))


def measure(score, gallery, refs, tests, thresholds):
    """内存中单查询，含打分与排序或判决。预热三次，不计 I/O、评价指标与校准。"""
    sample = tests[np.linspace(0, len(tests) - 1, min(20, len(tests)), dtype=int)]
    elapsed = []
    for i in np.r_[sample[:1].repeat(3), sample]:
        start = perf_counter()
        np.argsort(-score(i, gallery), kind="stable")
        mid = perf_counter()
        _ = anomaly(score(i, gallery[refs[i]])) > thresholds[i]
        end = perf_counter()
        elapsed.append((mid - start, end - mid))
    times = np.array(elapsed[3:]) * 1000
    return dict(bench_n=len(sample), b_ms=times[:, 0].mean(), c_ms=times[:, 1].mean(),
                b_median_ms=np.median(times[:, 0]), c_median_ms=np.median(times[:, 1]),
                b_p95_ms=np.percentile(times[:, 0], 95), c_p95_ms=np.percentile(times[:, 1], 95))


def evaluate(method, args, rows, results):
    start = perf_counter()
    def column(key):
        return np.array([r[key] for r in rows])

    ids, scenes, groups, cond = map(column, ("id", "scene", "group", "condition"))
    gallery = np.random.default_rng(SEED).permutation(np.flatnonzero(cond == "G"))
    queries = np.flatnonzero(cond != "G")
    tests = np.flatnonzero(np.isin(cond, ["N", "A"]))
    # refs 为图库列号。校准时每张 G 排除同位置组，测试时使用本场景全部 G。
    refs = [np.flatnonzero((scenes[gallery] == scenes[i]) &
                           ((cond[i] != "G") | (groups[gallery] != groups[i])))
            for i in range(len(rows))]
    if any(len(r) == 0 for r in refs):
        raise ValueError("每个场景至少需要两个独立的 G 位置组。")
    source = "dinov2" if method == "patchmean" else method
    path = args.root / "cache" / f"{source}.npz"
    local = method in ("orb", "sift")
    cache = path.with_name(f"{method}_bc.npz")
    manifest_sha256 = hashlib.sha256((args.root / "metadata.csv").read_bytes()).hexdigest()
    hit = False
    with np.load(path) as z:
        if not np.array_equal(z["ids"], ids) or z["manifest_sha256"].item() != manifest_sha256:
            raise ValueError(f"{path} 与清单不匹配，请重新提取特征。")
        if local:
            with path.open("rb") as f:
                sig = hashlib.file_digest(f, "sha256")
            sig.update(Path(__file__).read_bytes())
            sig.update(f"{cv2.__version__}/{np.__version__}/{method}".encode())
            if cache.exists():
                with np.load(cache) as old:
                    if old["signature"].item() == sig.hexdigest():
                        hit, matrix = True, old["matrix"]
                        bench = {key: old[key].item() for key in old.files
                                 if key not in ("signature", "matrix")}
            if not hit or args.benchmark:
                desc, counts = z["desc"], z["counts"]
                desc = [d[:min(CAP, int(n))] for d, n in zip(desc, counts)]
                norm = cv2.NORM_HAMMING if method == "orb" else cv2.NORM_L2

                def score(i, targets):
                    matcher = cv2.BFMatcher(norm)
                    return np.array([local_score(matcher, desc[i], desc[j]) for j in targets])
        else:
            x = z["patchmean" if method == "patchmean" else "features"].astype(np.float32)
            if not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) < 1e-8):
                raise ValueError(f"{path} 包含无效向量。")
            x /= np.linalg.norm(x, axis=1, keepdims=True)

            def score(i, targets):
                return np.clip(x[targets] @ x[i], -1, 1)

    if not hit:
        matrix = np.full((len(rows), len(gallery)), np.nan)
        # G 行只计算同场景、跨组参考项。C 测试直接复用 B 的查询行。
        def fill(i):
            cols = refs[i] if cond[i] == "G" else slice(None)
            matrix[i, cols] = score(i, gallery[cols])
        with ThreadPoolExecutor(max_workers=args.workers if local else 1) as pool:
            list(pool.map(fill, range(len(rows))))
    scored = perf_counter()

    b_rows = []
    for i in queries:
        rank = gallery[np.argsort(-matrix[i], kind="stable")]
        match = scenes[rank] == scenes[i]
        prec = np.cumsum(match) / np.arange(1, len(rank) + 1)
        q = dict(method=method, **{k: rows[i][k] for k in ("id", "scene", "condition", "variant")})
        for k in (1, 5, 10):
            q[f"r{k}"] = int(match[:k].any()) if len(rank) >= k else ""
        q.update(ap=prec[match].mean(), no_evidence=int(np.ptp(matrix[i]) == 0))
        for k in range(10):
            q[f"top{k+1}"] = ids[rank[k]] if k < len(rank) else ""
        b_rows.append(q)
    results["B_queries"].extend(b_rows)
    for scope in ("all", "scene", "condition", "variant"):
        for val in sorted({q.get(scope, "all") for q in b_rows}):
            part = [q for q in b_rows if q.get(scope, "all") == val]
            row = dict(method=method, scope=scope, value=val, n=len(part))
            for key in ("r1", "r5", "r10", "ap", "no_evidence"):
                row["map" if key == "ap" else key] = (np.mean([q[key] for q in part])
                                                       if part[0][key] != "" else "")
            results["B_summary"].append(row)

    by_scene, thresholds = [], {}
    for scene in np.unique(scenes):
        normal = [anomaly(matrix[i, refs[i]]) for i in gallery if scenes[i] == scene]
        threshold = np.quantile(normal, 0.95, method="higher")
        part = tests[scenes[tests] == scene]
        labels = cond[part] == "A"
        if not labels.any() or labels.all():
            raise ValueError(f"{scene} 需同时有 N 和 A。")
        values = np.array([anomaly(matrix[i, refs[i]]) for i in part])
        pred = values > threshold
        for i, y, v, p in zip(part, labels, values, pred):
            thresholds[i] = threshold
            closest = gallery[refs[i][np.argmax(matrix[i, refs[i]])]]
            results["C_queries"].append(dict(method=method, id=ids[i], scene=scene,
                variant=rows[i]["variant"], label=int(y), score=v, threshold=threshold,
                pred=int(p), ref1=ids[closest]))
        # 每场景仅 20×20 对，直接按胜率计算 AUROC，平局半分。
        delta = values[labels, None] - values[~labels]
        auc = np.mean(delta > 0) + 0.5 * np.mean(delta == 0)
        tp, fp = int(sum(pred & labels)), int(sum(pred & ~labels))
        fn, tn = int(sum(~pred & labels)), int(sum(~pred & ~labels))
        by_scene.append(dict(method=method, scene=scene, n=len(part), auroc=auc,
            f1=2 * tp / (2 * tp + fp + fn), threshold=threshold, tp=tp, fp=fp, fn=fn, tn=tn))
    results["C_summary"].extend(by_scene)
    results["C_summary"].append(dict(method=method, scene="macro", n=len(tests),
        auroc=np.mean([r["auroc"] for r in by_scene]), f1=np.mean([r["f1"] for r in by_scene])))
    if not hit or args.benchmark:
        bench = measure(score, gallery, refs, tests, thresholds)
        if local:
            temp = cache.with_suffix(".tmp.npz")
            np.savez(temp, matrix=matrix, signature=sig.hexdigest(), **bench)
            temp.replace(cache)
    mem = psutil.Process().memory_info()
    results["BC_timing"].append(dict(method=method, **bench, cache_hit=int(hit),
        bench_reused=int(hit and not args.benchmark), load_score_s=scored-start,
        total_s=perf_counter()-start, peak_rss_mib=getattr(mem, "peak_wset", mem.rss)/2**20))
    print(f"{method}: {len(queries)} 次检索，{len(tests)} 张异常测试，"
          f"{perf_counter()-start:.2f} s" + ("（复用局部得分）" if hit else ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/main"))
    parser.add_argument("--out", type=Path, default=Path("results/main"))
    parser.add_argument("--methods", nargs="+", choices=METHODS+["patchmean"], default=METHODS)
    parser.add_argument("--workers", type=int, default=6, help="局部匹配并行查询数")
    parser.add_argument("--benchmark", action="store_true", help="命中局部得分缓存仍重新测速")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with (args.root / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for key in ("id", "sha256"):
        if not rows or len({r[key] for r in rows}) != len(rows):
            parser.error(f"清单为空或 {key} 重复。")
    results = {k: [] for k in ("B_queries", "B_summary", "C_queries", "C_summary", "BC_timing")}
    for method in dict.fromkeys(args.methods):
        evaluate(method, args, rows, results)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in results.items():
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
