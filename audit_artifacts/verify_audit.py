#!/usr/bin/env python3
"""
Verification script for Temi Surface Anomaly Detection audit artifacts (R4-01 to R4-08).

Reproduces dataset counts, session-class-partition cross-tabulations, SHA-256 non-overlap,
60-patch grid coordinates, Table 3 metrics (including f-AnoGAN izif and pixel-map counts),
stratified waypoint/illuminance analyses, and (with --check_gallery) the frame_0621_wp3 score.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_patch_grid(height: int = 1080, width: int = 1920, patch_size: int = 256, overlap: float = 0.20):
    stride = max(1, int(round(patch_size * (1.0 - overlap))))

    def _axis_positions(length: int):
        positions = list(range(0, length - patch_size + 1, stride))
        if positions[-1] != length - patch_size:
            positions.append(length - patch_size)
        return positions

    ys = _axis_positions(height)
    xs = _axis_positions(width)
    return ys, xs, [(y, x) for y in ys for x in xs]


def binary_metrics(y_true, scores, tau):
    yt = np.asarray(y_true, dtype=int)
    yp = (np.asarray(scores, dtype=np.float64) >= float(tau)).astype(int)
    tp = int(np.logical_and(yp == 1, yt == 1).sum())
    fp = int(np.logical_and(yp == 1, yt == 0).sum())
    fn = int(np.logical_and(yp == 0, yt == 1).sum())
    tn = int(np.logical_and(yp == 0, yt == 0).sum())
    eps = 1e-12
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2.0 * prec * rec / (prec + rec + eps)
    acc = (tp + tn) / len(yt)
    spec = tn / (tn + fp)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": float(prec), "recall": float(rec),
        "f1": float(f1), "accuracy": float(acc), "specificity": float(spec),
    }


def main():
    parser = argparse.ArgumentParser(description="Verify Temi audit artifacts and Table 3.")
    parser.add_argument("--audit_dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data_root", type=Path, default=Path(__file__).resolve().parent.parent / "dataset_temi")
    parser.add_argument("--check_gallery", action="store_true", help="Re-run frozen checkpoints on frame_0621_wp3.")
    args = parser.parse_args()

    manifest = json.loads((args.audit_dir / "split_manifest.json").read_text(encoding="utf-8"))
    comp = json.loads((args.audit_dir / "comparison_summary.json").read_text(encoding="utf-8"))

    # 1. Verify split_manifest & frame_registry
    assert manifest["total_images"] == 5049, f"Expected 5049 raw images, got {manifest['total_images']}"
    with (args.audit_dir / "frame_registry.csv").open("r", encoding="utf-8", newline="") as f:
        reg_rows = list(csv.DictReader(f))
    assert len(reg_rows) == 1678, f"Expected 1678 valid deduplicated frames, got {len(reg_rows)}"

    split_counts = Counter(r["split"] for r in reg_rows)
    expected_splits = {
        "train/normal": 698,
        "val/normal": 150,
        "val/anomalous": 206,
        "test/normal": 149,
        "test/anomalous": 475,
    }
    assert dict(split_counts) == expected_splits, f"Split mismatch: {dict(split_counts)}"

    # Check 0 shared SHA-256 across splits (normal vs normal, val/anomalous vs test/anomalous, normal vs anomalous)
    hashes_by_split = defaultdict(set)
    for r in reg_rows:
        hashes_by_split[r["split"]].add(r["sha256"].strip().lower())
    split_names = list(expected_splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            overlap = hashes_by_split[split_names[i]] & hashes_by_split[split_names[j]]
            assert not overlap, f"SHA-256 overlap between {split_names[i]} and {split_names[j]}"

    print("[PASS] Dataset registry: 5,049 raw -> 1,678 stabilized deduplicated frames; 0 shared SHA-256 across splits.")
    print("       Session x Class x Partition (valid frames):")
    sess_cross = Counter((r["session"], r["category"], r["split"]) for r in reg_rows)
    for k in sorted(sess_cross):
        print(f"         session={k[0]:14s} | class={k[1]:9s} | split={k[2]:14s} -> {sess_cross[k]}")

    # 2. Verify 60-patch grid
    ys, xs, grid = compute_patch_grid(1080, 1920, 256, 0.20)
    assert len(grid) == 60 and len(ys) == 6 and len(xs) == 10
    assert ys == [0, 205, 410, 615, 820, 824]
    assert xs == [0, 205, 410, 615, 820, 1025, 1230, 1435, 1640, 1664]
    print(f"[PASS] Patch grid: 60 patches (6x10); ys={ys} (last step=4 px); xs={xs} (last step=24 px).")

    # 3. Recompute Table 3 from predictions_test_seed42.csv
    with (args.audit_dir / "predictions_test_seed42.csv").open("r", encoding="utf-8", newline="") as f:
        pred_rows = list(csv.DictReader(f))
    assert len(pred_rows) == 624

    y_true = [int(r["label"]) for r in pred_rows]
    assert y_true.count(0) == 149 and y_true.count(1) == 475

    cae_scores = [float(r["conv_ae_score_p99"]) for r in pred_rows]
    cae_tau_img = float(pred_rows[0]["conv_ae_tau_img"])
    cae_px = [int(r["conv_ae_mask_px_ge25"]) for r in pred_rows]

    fan_scores = [float(r["f_anogan_score_p99"]) for r in pred_rows]
    fan_tau_img = float(pred_rows[0]["f_anogan_tau_img"])
    fan_px = [int(r["f_anogan_mask_px_ge25"]) for r in pred_rows]

    izif_scores = [float(r["f_anogan_score_izif"]) for r in pred_rows]
    izif_tau = float(pred_rows[0]["f_anogan_tau_izif"])

    cae_cls = binary_metrics(y_true, cae_scores, cae_tau_img)
    fan_cls = binary_metrics(y_true, fan_scores, fan_tau_img)
    izif_cls = binary_metrics(y_true, izif_scores, izif_tau)

    cae_auroc = float(roc_auc_score(y_true, cae_scores))
    cae_auprc = float(average_precision_score(y_true, cae_scores))
    fan_auroc = float(roc_auc_score(y_true, fan_scores))
    fan_auprc = float(average_precision_score(y_true, fan_scores))
    izif_auroc = float(roc_auc_score(y_true, izif_scores))
    izif_auprc = float(average_precision_score(y_true, izif_scores))

    # Validate against comparison_summary.json
    cae_ref = comp["runs"]["conv_ae"][0]["test_metrics"]
    fan_ref = comp["runs"]["f_anogan"][0]["test_metrics"]

    assert abs(cae_auroc - cae_ref["image_auroc"]) < 1e-6
    assert abs(cae_auprc - cae_ref["image_auprc"]) < 1e-6
    assert (cae_cls["tp"], cae_cls["tn"], cae_cls["fp"], cae_cls["fn"]) == (471, 141, 8, 4)
    assert abs(fan_auroc - fan_ref["image_auroc"]) < 1e-6
    assert abs(fan_auprc - fan_ref["image_auprc"]) < 1e-6
    assert (fan_cls["tp"], fan_cls["tn"], fan_cls["fp"], fan_cls["fn"]) == (444, 132, 17, 31)
    assert abs(izif_auroc - fan_ref["image_auroc_izif"]) < 1e-6
    assert abs(izif_auprc - fan_ref["image_auprc_izif"]) < 1e-6
    assert abs(izif_cls["f1"] - fan_ref["image_f1_izif"]) < 1e-6

    total_norm_px = 149 * 1920 * 1080
    cae_norm_fp_px = sum(px for px, y in zip(cae_px, y_true) if y == 0)
    fan_norm_fp_px = sum(px for px, y in zip(fan_px, y_true) if y == 0)
    cae_norm_clean = sum(1 for px, y in zip(cae_px, y_true) if y == 0 and px == 0)
    fan_norm_clean = sum(1 for px, y in zip(fan_px, y_true) if y == 0 and px == 0)

    assert abs((cae_norm_fp_px / total_norm_px) - cae_ref["normal_fpr_px"]) < 1e-9
    assert abs((fan_norm_fp_px / total_norm_px) - fan_ref["normal_fpr_px"]) < 1e-9
    assert abs((cae_norm_clean / 149.0) - cae_ref["image_specificity_normal"]) < 1e-9
    assert abs((fan_norm_clean / 149.0) - fan_ref["image_specificity_normal"]) < 1e-9

    print("[PASS] Table 3 metrics verified against comparison_summary.json:")
    print(f"       Conv-AE (p99): AUROC={cae_auroc:.4f}, AUPRC={cae_auprc:.4f}, F1={cae_cls['f1']:.4f}, Acc={cae_cls['accuracy']:.4f}, TP/TN/FP/FN={cae_cls['tp']}/{cae_cls['tn']}/{cae_cls['fp']}/{cae_cls['fn']}")
    print(f"         Pixel FPR={cae_norm_fp_px}/{total_norm_px} ({cae_norm_fp_px/total_norm_px:.6f}), Pixel-map spec={cae_norm_clean}/149 ({cae_norm_clean/149:.4f})")
    print(f"       f-AnoGAN (p99): AUROC={fan_auroc:.4f}, AUPRC={fan_auprc:.4f}, F1={fan_cls['f1']:.4f}, Acc={fan_cls['accuracy']:.4f}, TP/TN/FP/FN={fan_cls['tp']}/{fan_cls['tn']}/{fan_cls['fp']}/{fan_cls['fn']}")
    print(f"         Pixel FPR={fan_norm_fp_px}/{total_norm_px} ({fan_norm_fp_px/total_norm_px:.6f}), Pixel-map spec={fan_norm_clean}/149 ({fan_norm_clean/149:.4f})")
    print(f"       f-AnoGAN (izif): AUROC={izif_auroc:.4f}, AUPRC={izif_auprc:.4f}, F1={izif_cls['f1']:.4f}, Acc={izif_cls['accuracy']:.4f}, TP/TN/FP/FN={izif_cls['tp']}/{izif_cls['tn']}/{izif_cls['fp']}/{izif_cls['fn']}")
    iz_norm = [s for s, y in zip(izif_scores, y_true) if y == 0]
    iz_anom = [s for s, y in zip(izif_scores, y_true) if y == 1]
    print(f"         izif mean normal vs. anomalous = {np.mean(iz_norm):.4f} vs. {np.mean(iz_anom):.4f}")

    # 4. Stratified analysis by waypoint and overlapping lux range [47, 142]
    print("[INFO] Stratified analysis (overlapping lux [47, 142] and per-waypoint):")
    lux_vals = [float(r["lux"]) for r in pred_rows]
    mask_ov = [47.0 <= lx <= 142.0 for lx in lux_vals]
    y_ov = [y for y, m in zip(y_true, mask_ov) if m]
    print(f"       Lux [47, 142] (N={len(y_ov)}, norm={y_ov.count(0)}, anom={y_ov.count(1)}): "
          f"Conv-AE AUROC={roc_auc_score(y_ov, [s for s, m in zip(cae_scores, mask_ov) if m]):.4f} | "
          f"f-AnoGAN(p99) AUROC={roc_auc_score(y_ov, [s for s, m in zip(fan_scores, mask_ov) if m]):.4f} | "
          f"f-AnoGAN(izif) AUROC={roc_auc_score(y_ov, [s for s, m in zip(izif_scores, mask_ov) if m]):.4f}")

    for wp in sorted(set(r["waypoint"] for r in pred_rows)):
        idx = [i for i, r in enumerate(pred_rows) if r["waypoint"] == wp]
        yw = [y_true[i] for i in idx]
        ca_c = binary_metrics(yw, [cae_scores[i] for i in idx], cae_tau_img)
        fn_c = binary_metrics(yw, [fan_scores[i] for i in idx], fan_tau_img)
        print(f"       {wp}: N={len(idx)} (norm={yw.count(0)}, anom={yw.count(1)}) | "
              f"Conv-AE AUROC={roc_auc_score(yw, [cae_scores[i] for i in idx]):.4f} (FP={ca_c['fp']}, FN={ca_c['fn']}) | "
              f"f-AnoGAN(p99) AUROC={roc_auc_score(yw, [fan_scores[i] for i in idx]):.4f} (FP={fn_c['fp']}, FN={fn_c['fn']}) | "
              f"izif AUROC={roc_auc_score(yw, [izif_scores[i] for i in idx]):.4f}")

    # 5. Optional checkpoint gallery reproduction check
    if args.check_gallery:
        import cv2
        import torch
        sys.path.insert(0, str(args.data_root))
        from dataset import preprocess_frame, rgb_patch_to_tensor
        from models import ConvAutoencoder, FAnoGAN

        img_path = args.data_root / "test" / "anomalous" / "frame_0621_wp3.jpg"
        assert img_path.exists(), f"Missing gallery image: {img_path}"
        img_rgb = preprocess_frame(cv2.imread(str(img_path), cv2.IMREAD_COLOR))
        device = "cuda" if torch.cuda.is_available() else "cpu"

        for name, ckpt_rel, builder, exp_score, exp_idx, exp_yx in [
            ("conv_ae", "outputs_temi/conv_ae/seed_42/best_conv_ae.pt", lambda: ConvAutoencoder(z_dim=256), 0.29599935, 8, (0, 1640)),
            ("f_anogan", "outputs_temi/f_anogan/seed_42/best_f_anogan.pt", lambda: FAnoGAN(z_dim=128), 0.50611019, 9, (0, 1664)),
        ]:
            ckpt = torch.load(args.data_root / ckpt_rel, map_location=device, weights_only=False)
            model = builder().to(device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            best_p99 = -1.0
            best_idx = -1
            best_yx = None
            with torch.no_grad():
                for idx_p, (y, x) in enumerate(grid):
                    xb = rgb_patch_to_tensor(img_rgb[y:y+256, x:x+256]).unsqueeze(0).to(device)
                    _, rb = model.reconstruct_and_residual(xb)
                    v = float(np.percentile(rb.cpu().numpy()[0], 99.0))
                    if v > best_p99:
                        best_p99 = v
                        best_idx = idx_p
                        best_yx = (y, x)
            assert abs(best_p99 - exp_score) < 1e-4, f"{name} gallery score mismatch: {best_p99} vs {exp_score}"
            assert best_idx == exp_idx and best_yx == exp_yx, f"{name} patch mismatch: {best_idx} {best_yx}"
            print(f"[PASS] Gallery frame_0621_wp3 ({name}): score_p99={best_p99:.4f} at patch #{best_idx} {best_yx}")


if __name__ == "__main__":
    main()
