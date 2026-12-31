"""Reproduce Task B pooling comparisons from the formal DINOv2 cache."""
import csv
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/main"
OUT = ROOT / "results/main_pooling"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm < 1e-8).any():
        raise ValueError("Invalid feature vector")
    return x / norm


def main():
    manifest = DATA / "metadata.csv"
    rows = read(manifest)
    ids = np.array([r["id"] for r in rows])
    scenes = np.array([r["scene"] for r in rows])
    gallery_mask = np.array([r["condition"] == "G" for r in rows])
    gallery = np.random.default_rng(2026).permutation(np.flatnonzero(gallery_mask))
    with np.load(DATA / "cache/dinov2.npz") as z:
        if (not np.array_equal(ids, z["ids"]) or
                z["manifest_sha256"].item() != hashlib.sha256(manifest.read_bytes()).hexdigest()):
            raise ValueError("Cache does not match formal image manifest")
        cls = unit(z["features"].astype(np.float32))
        patch = unit(z["patchmean"].astype(np.float32))
    features = {"dinov2": cls, "patchmean": patch,
                "concat": unit(np.concatenate([cls, patch], axis=1))}
    queries, summary, pairs = [], [], []
    for method, x in features.items():
        reference = {}
        if method != "concat":
            source = "main" if method == "dinov2" else "main_extra"
            reference = {r["id"]: r for r in read(ROOT / "results" / source / "B_queries.csv")
                         if r["method"] == method}
            if len(reference) != 350:
                raise ValueError("Incomplete reference queries")
        results = {}
        for i in np.flatnonzero(~gallery_mask):
            scores = np.clip(x[gallery] @ x[i], -1, 1)
            rank = gallery[np.argsort(-scores, kind="stable")]
            match = scenes[rank] == scenes[i]
            precision = match.cumsum() / np.arange(1, len(rank) + 1)
            q = dict(method=method, **{k: rows[i][k] for k in
                     ("id", "scene", "condition", "variant", "group", "slot", "path")})
            q.update({f"r{k}": int(match[:k].any()) for k in (1, 5, 10)})
            q.update(ap=precision[match].mean(), no_evidence=int(np.ptp(scores) == 0))
            q.update({f"top{k}": ids[j] for k, j in enumerate(rank[:10], 1)})
            if reference:
                old = reference[q["id"]]
                if (abs(q["ap"] - float(old["ap"])) > 1e-12 or
                        any(str(q[k]) != old[k] for k in old if k != "ap")):
                    raise ValueError(f"Reference mismatch: {method} {ids[i]}")
            results[q["id"]] = q
            queries.append(q)
        for scope in ("all", "scene", "condition", "variant"):
            for value in sorted({r.get(scope, "all") for r in results.values()}):
                part = [r for r in results.values() if r.get(scope, "all") == value]
                s = dict(method=method, scope=scope, value=value, n=len(part))
                for key in ("r1", "r5", "r10", "no_evidence"):
                    s[key] = np.mean([r[key] for r in part])
                s["map"] = np.mean([r["ap"] for r in part])
                summary.append(s)
        for a in results.values():
            if a["condition"] != "A":
                continue
            n = results[a["id"].replace("_A_", "_N_")]
            if any(a[k] != n[k] for k in ("scene", "group", "slot")):
                raise ValueError("Unmatched normal control")
            pairs.append(dict(method=method, variant=a["variant"], normal=n["id"],
                              occluded=a["id"], normal_r1=n["r1"], occluded_r1=a["r1"],
                              normal_ap=n["ap"], occluded_ap=a["ap"], delta_ap=a["ap"]-n["ap"]))
    paired_summary = []
    for method, variant in sorted({(p["method"], p["variant"]) for p in pairs}):
        group = [p for p in pairs if (p["method"], p["variant"]) == (method, variant)]
        changes = {scene: 100 * np.mean([p["delta_ap"] for p in group
                                        if p["normal"].startswith(scene + "_")])
                   for scene in np.unique(scenes)}
        paired_summary.append(dict(
            method=method, variant=variant, n=len(group),
            normal_map=np.mean([p["normal_ap"] for p in group]),
            occluded_map=np.mean([p["occluded_ap"] for p in group]),
            normal_hits=sum(p["normal_r1"] for p in group),
            occluded_hits=sum(p["occluded_r1"] for p in group),
            delta_pp=100 * np.mean([p["delta_ap"] for p in group]),
            scene_sd_pp=np.std(list(changes.values()), ddof=1),
            scenes_down=sum(change < 0 for change in changes.values()), **changes))
    OUT.mkdir(parents=True, exist_ok=True)
    save("B_pair_summary.csv", paired_summary)
    save("B_queries.csv", queries)
    save("B_summary.csv", summary)
    save("B_pairs.csv", pairs)


if __name__ == "__main__":
    main()
