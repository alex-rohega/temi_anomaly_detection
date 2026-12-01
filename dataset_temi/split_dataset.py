"""
Burst-aware chronological split for Temi anomaly detection dataset.

Moves anomalous images out of train/anomalous/ and partitions both normal
(per source_folder: 70% train / 15% val / 15% test) and anomalous
(0% train / 30% val / 70% test) at the burst level so consecutive frames
from the same burst never leak across splits.
"""

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _load_and_validate_csv(folder: Path, default_source: str) -> Tuple[List[str], List[dict]]:
    meta_path = folder / "metadata.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata.csv in {folder}")

    with meta_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty metadata.csv in {folder}")
        fieldnames = list(reader.fieldnames)
        rows = [dict(r) for r in reader]

    disk_images = {p.name: p for p in _list_images(folder)}
    csv_filenames = set()
    for row in rows:
        fname = (row.get("filename") or "").strip()
        if not fname:
            raise ValueError(f"Row with empty filename in {meta_path}")
        if fname not in disk_images:
            raise FileNotFoundError(f"Image '{fname}' listed in {meta_path} does not exist in {folder}")
        if fname in csv_filenames:
            raise ValueError(f"Duplicate filename '{fname}' in {meta_path}")
        csv_filenames.add(fname)
        if not (row.get("source_folder") or "").strip():
            row["_group_source"] = default_source
        else:
            row["_group_source"] = row["source_folder"].strip()

    unlisted = set(disk_images.keys()) - csv_filenames
    if unlisted:
        raise RuntimeError(
            f"Found {len(unlisted)} unlisted image(s) in {folder}: {sorted(unlisted)[:5]}"
        )

    return fieldnames, rows


def _group_into_bursts(rows: List[dict], burst_window_ms: int = 2000) -> List[List[dict]]:
    sorted_rows = sorted(rows, key=lambda r: int(r["t_cap_ms"]))
    if not sorted_rows:
        return []

    bursts: List[List[dict]] = [[sorted_rows[0]]]
    for row in sorted_rows[1:]:
        prev = bursts[-1][-1]
        same_wp = (row.get("waypoint") or "").strip() == (prev.get("waypoint") or "").strip()
        same_src = row["_group_source"] == prev["_group_source"]
        dt = abs(int(row["t_cap_ms"]) - int(prev["t_cap_ms"]))
        if same_wp and same_src and dt <= burst_window_ms:
            bursts[-1].append(row)
        else:
            bursts.append([row])
    return bursts


def _dedup_stabilized_count(bursts: List[List[dict]]) -> int:
    count = 0
    for b in bursts:
        if any((r.get("nav_status") or "").strip() == "STATIC_STABILIZED" for r in b):
            count += 1
    return count


def _split_summary(bursts: List[List[dict]]) -> dict:
    rows = [r for b in bursts for r in b]
    ts = [int(r["t_cap_ms"]) for r in rows] if rows else []
    return {
        "raw_images": len(rows),
        "bursts": len(bursts),
        "stabilized_deduped_frames": _dedup_stabilized_count(bursts),
        "by_waypoint": dict(sorted(Counter((r.get("waypoint") or "").strip() for r in rows).items())),
        "by_source_folder": dict(sorted(Counter(r["_group_source"] for r in rows).items())),
        "by_nav_status": dict(sorted(Counter((r.get("nav_status") or "").strip() for r in rows).items())),
        "t_cap_ms_min": min(ts) if ts else None,
        "t_cap_ms_max": max(ts) if ts else None,
    }


def _write_split_metadata(folder: Path, fieldnames: List[str], bursts: List[List[dict]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows = [r for b in bursts for r in b]
    rows.sort(key=lambda r: int(r["t_cap_ms"]))
    out_csv = folder / "metadata.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def split_dataset(data_root: Path, burst_window_ms: int = 2000, force: bool = False) -> dict:
    target_dirs = [
        data_root / "val" / "normal",
        data_root / "val" / "anomalous",
        data_root / "test" / "normal",
        data_root / "test" / "anomalous",
    ]
    if not force:
        for td in target_dirs:
            existing = _list_images(td)
            if existing:
                raise RuntimeError(
                    f"Target split directory {td} already contains {len(existing)} images. "
                    f"Pass --force to override."
                )

    train_normal_dir = data_root / "train" / "normal"
    train_anom_dir = data_root / "train" / "anomalous"

    norm_fields, norm_rows = _load_and_validate_csv(train_normal_dir, default_source="normal")
    anom_fields, anom_rows = _load_and_validate_csv(train_anom_dir, default_source="anomalous")

    # Verify zero sha256 overlap between normal and anomalous before moving anything
    norm_hashes = {(r.get("sha256") or "").strip().lower() for r in norm_rows if (r.get("sha256") or "").strip()}
    anom_hashes = {(r.get("sha256") or "").strip().lower() for r in anom_rows if (r.get("sha256") or "").strip()}
    cross_hashes = norm_hashes & anom_hashes
    if cross_hashes:
        raise RuntimeError(f"Found {len(cross_hashes)} identical SHA-256 hashes between normal and anomalous!")

    # Group normal rows by source_folder and burst, then split 70/15/15 chronologically per session
    norm_by_src: Dict[str, List[dict]] = defaultdict(list)
    for r in norm_rows:
        norm_by_src[r["_group_source"]].append(r)

    train_norm_bursts: List[List[dict]] = []
    val_norm_bursts: List[List[dict]] = []
    test_norm_bursts: List[List[dict]] = []

    for src in sorted(norm_by_src.keys()):
        bursts = _group_into_bursts(norm_by_src[src], burst_window_ms=burst_window_ms)
        bursts.sort(key=lambda b: int(b[0]["t_cap_ms"]))
        n = len(bursts)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.15))
        n_test = n - n_train - n_val
        if n_train < 1 or n_val < 1 or n_test < 1:
            raise RuntimeError(f"Session '{src}' has too few bursts ({n}) to split 70/15/15.")
        train_norm_bursts.extend(bursts[:n_train])
        val_norm_bursts.extend(bursts[n_train : n_train + n_val])
        test_norm_bursts.extend(bursts[n_train + n_val :])

    train_norm_bursts.sort(key=lambda b: int(b[0]["t_cap_ms"]))
    val_norm_bursts.sort(key=lambda b: int(b[0]["t_cap_ms"]))
    test_norm_bursts.sort(key=lambda b: int(b[0]["t_cap_ms"]))

    # Group anomalous rows by burst and split 0/30/70 chronologically
    anom_bursts = _group_into_bursts(anom_rows, burst_window_ms=burst_window_ms)
    anom_bursts.sort(key=lambda b: int(b[0]["t_cap_ms"]))
    n_anom = len(anom_bursts)
    n_val_anom = int(round(n_anom * 0.30))
    val_anom_bursts = anom_bursts[:n_val_anom]
    test_anom_bursts = anom_bursts[n_val_anom:]

    # Execute file moves
    moves: List[dict] = []

    def _move_bursts(bursts: List[List[dict]], src_dir: Path, dst_dir: Path) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for b in bursts:
            for r in b:
                fname = r["filename"].strip()
                src_path = src_dir / fname
                dst_path = dst_dir / fname
                shutil.move(str(src_path), str(dst_path))
                moves.append({"src": str(src_path), "dst": str(dst_path)})

    _move_bursts(val_norm_bursts, train_normal_dir, data_root / "val" / "normal")
    _move_bursts(test_norm_bursts, train_normal_dir, data_root / "test" / "normal")
    _move_bursts(val_anom_bursts, train_anom_dir, data_root / "val" / "anomalous")
    _move_bursts(test_anom_bursts, train_anom_dir, data_root / "test" / "anomalous")

    # Write updated metadata.csv in all 5 splits
    _write_split_metadata(data_root / "train" / "normal", norm_fields, train_norm_bursts)
    _write_split_metadata(data_root / "val" / "normal", norm_fields, val_norm_bursts)
    _write_split_metadata(data_root / "test" / "normal", norm_fields, test_norm_bursts)
    _write_split_metadata(data_root / "val" / "anomalous", anom_fields, val_anom_bursts)
    _write_split_metadata(data_root / "test" / "anomalous", anom_fields, test_anom_bursts)

    # Remove train/anomalous/metadata.csv and empty train/anomalous directory
    rem_anom_imgs = _list_images(train_anom_dir)
    if rem_anom_imgs:
        raise RuntimeError(f"Expected 0 remaining images in {train_anom_dir}, found {len(rem_anom_imgs)}")
    anom_meta = train_anom_dir / "metadata.csv"
    if anom_meta.exists():
        anom_meta.unlink()
    if train_anom_dir.exists():
        train_anom_dir.rmdir()

    # Built-in verification across all 5 splits
    split_folders = {
        "train/normal": data_root / "train" / "normal",
        "val/normal": data_root / "val" / "normal",
        "test/normal": data_root / "test" / "normal",
        "val/anomalous": data_root / "val" / "anomalous",
        "test/anomalous": data_root / "test" / "anomalous",
    }

    disk_counts = {k: len(_list_images(v)) for k, v in split_folders.items()}
    total_expected = len(norm_rows) + len(anom_rows)
    total_actual = sum(disk_counts.values())
    if total_actual != total_expected:
        raise AssertionError(f"Image count mismatch: expected {total_expected}, got {total_actual}")

    # Verify zero filename / sha256 overlap across splits
    def _collect_keys(bursts: List[List[dict]]) -> Tuple[set, set]:
        fnames = {r["filename"].strip() for b in bursts for r in b}
        hashes = {(r.get("sha256") or "").strip().lower() for b in bursts for r in b if (r.get("sha256") or "").strip()}
        return fnames, hashes

    fn_tr_n, sh_tr_n = _collect_keys(train_norm_bursts)
    fn_va_n, sh_va_n = _collect_keys(val_norm_bursts)
    fn_te_n, sh_te_n = _collect_keys(test_norm_bursts)
    fn_va_a, sh_va_a = _collect_keys(val_anom_bursts)
    fn_te_a, sh_te_a = _collect_keys(test_anom_bursts)

    assert not (fn_tr_n & fn_va_n), "Filename overlap train/normal vs val/normal"
    assert not (fn_tr_n & fn_te_n), "Filename overlap train/normal vs test/normal"
    assert not (fn_va_n & fn_te_n), "Filename overlap val/normal vs test/normal"
    assert not (fn_va_a & fn_te_a), "Filename overlap val/anomalous vs test/anomalous"
    assert not (sh_tr_n & sh_va_n), "SHA256 overlap train/normal vs val/normal"
    assert not (sh_tr_n & sh_te_n), "SHA256 overlap train/normal vs test/normal"
    assert not (sh_va_n & sh_te_n), "SHA256 overlap val/normal vs test/normal"
    assert not (sh_va_a & sh_te_a), "SHA256 overlap val/anomalous vs test/anomalous"

    summaries = {
        "train/normal": _split_summary(train_norm_bursts),
        "val/normal": _split_summary(val_norm_bursts),
        "test/normal": _split_summary(test_norm_bursts),
        "val/anomalous": _split_summary(val_anom_bursts),
        "test/anomalous": _split_summary(test_anom_bursts),
    }

    expected_wps = {"wp1", "wp2", "wp3", "wp4", "wp5", "wp6"}
    for split_name, s in summaries.items():
        missing_wps = expected_wps - set(s["by_waypoint"].keys())
        assert not missing_wps, f"Split {split_name} missing waypoints: {missing_wps}"

    manifest = {
        "data_root": str(data_root),
        "burst_window_ms": burst_window_ms,
        "total_images": total_actual,
        "disk_counts": disk_counts,
        "summaries": summaries,
        "total_moves": len(moves),
        "moves": moves,
    }
    manifest_path = data_root / "split_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Burst-aware chronological split for Temi dataset.")
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path("/home/cdia-1/Documentos/temi_anomaly_detection/dataset_temi"),
    )
    parser.add_argument("--burst_window_ms", type=int, default=2000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = split_dataset(args.data_root, burst_window_ms=args.burst_window_ms, force=args.force)
    print(f"Split complete. Total images across 5 splits: {manifest['total_images']}")
    print(f"Total files moved: {manifest['total_moves']}")
    for split_name, s in manifest["summaries"].items():
        print(
            f"  {split_name:<15} | raw={s['raw_images']:4d} | bursts={s['bursts']:3d} | "
            f"stabilized_dedup={s['stabilized_deduped_frames']:3d} | wps={s['by_waypoint']}"
        )


if __name__ == "__main__":
    main()
