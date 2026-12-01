"""
Une 2 o más carpetas de captura de Temi Platform (cada una con sus imágenes y su metadata.csv)
en una sola carpeta unificada sin sobrescribir nombres de archivo ni colisionar frame_id.

Características:
  - Reindexa frame_id de forma consecutiva (1..N) y renombra archivos sin colisión (frame_00001_wp1.jpg).
  - Detecta automáticamente si las imágenes están junto a metadata.csv o dentro de subcarpetas (ej. images/, frames/).
  - Opcionalmente verifica integridad SHA-256, elimina duplicados exactos por sha256 y filtra nav_status.
  - Nunca modifica ni borra las carpetas originales.

Uso:
  python merge_datasets.py \
      --inputs /ruta/carpeta_1 /ruta/carpeta_2 \
      --output /ruta/dataset_unificado
"""

import argparse
import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_image_lookup(folder: Path) -> Dict[str, Path]:
    """Índice auxiliar por nombre de archivo por si las imágenes están en subcarpetas."""
    lookup: Dict[str, Path] = {}
    for p in folder.rglob("*"):
        if p.is_file() and p.name != "metadata.csv":
            lookup.setdefault(p.name, p)
    return lookup


def locate_image(folder: Path, filename: str, fallback_lookup: Optional[Dict[str, Path]] = None) -> Optional[Path]:
    candidates = [
        folder / filename,
        folder / "images" / filename,
        folder / "frames" / filename,
    ]
    for c in candidates:
        if c.is_file():
            return c
    if fallback_lookup is not None:
        return fallback_lookup.get(Path(filename).name)
    return None


def copy_or_link(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        dst.hardlink_to(src)
    elif mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        raise ValueError(f"Modo de copia no soportado: {mode}")


def merge_folders(
    input_dirs: List[Path],
    output_dir: Path,
    images_subdir: str = "",
    copy_mode: str = "copy",
    sort_by_time: bool = False,
    verify_sha256: bool = False,
    deduplicate_sha256: bool = False,
    only_stabilized: bool = False,
    exclude_unreliable: bool = False,
    strict_columns: bool = False,
) -> None:
    if len(input_dirs) < 2:
        raise ValueError("Debes proporcionar al menos 2 carpetas en --inputs.")

    for d in input_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"No existe la carpeta de entrada: {d}")
        if not (d / "metadata.csv").is_file():
            raise FileNotFoundError(f"No se encontró metadata.csv dentro de: {d}")

    output_dir.mkdir(parents=True, exist_ok=True)
    img_out_dir = output_dir / images_subdir if images_subdir else output_dir
    img_out_dir.mkdir(parents=True, exist_ok=True)

    collected_records: List[dict] = []
    base_fieldnames: Optional[List[str]] = None

    stats = {
        "per_folder_loaded": Counter(),
        "missing_files": 0,
        "corrupt_sha256": 0,
        "skipped_nav_status": 0,
        "duplicates_sha256": 0,
    }
    seen_hashes = set()

    for idx_folder, folder in enumerate(input_dirs, start=1):
        meta_path = folder / "metadata.csv"
        fallback_lookup: Optional[Dict[str, Path]] = None
        print(f"[{idx_folder}/{len(input_dirs)}] Leyendo '{folder}'...", flush=True)

        with meta_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"metadata.csv está vacío en {folder}")

            if base_fieldnames is None:
                base_fieldnames = list(reader.fieldnames)
            elif list(reader.fieldnames) != base_fieldnames:
                # Permite unir conservando todas las columnas en orden sin perder datos
                for col in reader.fieldnames:
                    if col not in base_fieldnames:
                        base_fieldnames.append(col)

            for row_idx, row in enumerate(reader, start=1):
                if row_idx % 200 == 0:
                    print(f"  [{folder.name}] Procesadas {row_idx} filas...", flush=True)

                nav_status = (row.get("nav_status") or "").strip()
                if only_stabilized and nav_status != "STATIC_STABILIZED":
                    stats["skipped_nav_status"] += 1
                    continue
                if exclude_unreliable and "UNRELIABLE" in nav_status.upper():
                    stats["skipped_nav_status"] += 1
                    continue

                orig_filename = (row.get("filename") or "").strip()
                img_path = locate_image(folder, orig_filename)
                if img_path is None:
                    if fallback_lookup is None:
                        fallback_lookup = build_image_lookup(folder)
                    img_path = locate_image(folder, orig_filename, fallback_lookup)

                if img_path is None:
                    stats["missing_files"] += 1
                    print(f"  [AVISO] Imagen no encontrada: {orig_filename} (en {folder.name})", flush=True)
                    continue

                row_sha = (row.get("sha256") or "").strip().lower()
                if verify_sha256 and row_sha:
                    actual_sha = sha256_file(img_path).lower()
                    if actual_sha != row_sha:
                        stats["corrupt_sha256"] += 1
                        print(f"  [AVISO] SHA-256 corrupto descartado: {img_path}", flush=True)
                        continue

                if deduplicate_sha256:
                    key_hash = row_sha if row_sha else sha256_file(img_path).lower()
                    if key_hash in seen_hashes:
                        stats["duplicates_sha256"] += 1
                        continue
                    seen_hashes.add(key_hash)

                collected_records.append(
                    {
                        "row": row,
                        "img_path": img_path,
                        "source_folder": folder.name,
                        "orig_frame_id": row.get("frame_id", ""),
                        "orig_filename": orig_filename,
                    }
                )
                stats["per_folder_loaded"][folder.name] += 1

        print(f"  [{folder.name}] Listo: {stats['per_folder_loaded'][folder.name]} frames válidos.", flush=True)

    if not collected_records:
        raise RuntimeError("No quedó ningún registro válido para unir.")

    if sort_by_time:
        collected_records.sort(key=lambda rec: int(rec["row"].get("t_cap_ms") or 0))

    assert base_fieldnames is not None
    out_fieldnames = list(base_fieldnames)
    if not strict_columns:
        for extra_col in ("source_folder", "orig_frame_id", "orig_filename"):
            if extra_col not in out_fieldnames:
                out_fieldnames.append(extra_col)

    total_to_copy = len(collected_records)
    print(f"Copiando {total_to_copy} imágenes hacia '{img_out_dir}' (modo={copy_mode})...", flush=True)

    pad_width = max(5, len(str(total_to_copy)))
    wp_counter = Counter()
    mode_counter = Counter()
    status_counter = Counter()

    out_meta_path = output_dir / "metadata.csv"
    with out_meta_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=out_fieldnames, extrasaction="ignore")
        writer.writeheader()

        for new_id, rec in enumerate(collected_records, start=1):
            row = dict(rec["row"])
            src_img: Path = rec["img_path"]
            ext = src_img.suffix.lower() or ".jpg"
            wp = (row.get("waypoint") or "").strip()
            new_filename = f"frame_{new_id:0{pad_width}d}_{wp}{ext}" if wp else f"frame_{new_id:0{pad_width}d}{ext}"

            dst_img = img_out_dir / new_filename
            copy_or_link(src_img, dst_img, mode=copy_mode)

            row["frame_id"] = str(new_id)
            row["filename"] = f"{images_subdir}/{new_filename}" if images_subdir else new_filename
            if not strict_columns:
                row["source_folder"] = rec["source_folder"]
                row["orig_frame_id"] = rec["orig_frame_id"]
                row["orig_filename"] = rec["orig_filename"]

            writer.writerow(row)

            wp_counter[wp or "N/A"] += 1
            mode_counter[(row.get("mode") or "N/A").strip()] += 1
            status_counter[(row.get("nav_status") or "N/A").strip()] += 1

            if new_id % 200 == 0 or new_id == total_to_copy:
                print(f"  Copiados {new_id}/{total_to_copy} frames...", flush=True)

    print("\n" + "=" * 68)
    print("UNIFICACIÓN COMPLETADA")
    print("=" * 68)
    for folder_name, count in stats["per_folder_loaded"].items():
        print(f"  - Carpeta '{folder_name}': {count} frames incluidos")
    print(f"  Total unificado          : {len(collected_records)} frames")
    print(f"  Imágenes faltantes       : {stats['missing_files']}")
    print(f"  SHA-256 corruptos        : {stats['corrupt_sha256']}")
    print(f"  Duplicados omitidos      : {stats['duplicates_sha256']}")
    print(f"  Filtrados por nav_status : {stats['skipped_nav_status']}")
    print(f"  Distribución waypoints   : {dict(sorted(wp_counter.items()))}")
    print(f"  Distribución modos       : {dict(mode_counter)}")
    print(f"  Distribución nav_status  : {dict(status_counter)}")
    print(f"  Metadata generado en     : {out_meta_path}")
    print("=" * 68)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Une 2 o más carpetas de dataset Temi con sus respectivos metadata.csv en una sola."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Rutas a las 2 (o más) carpetas de entrada que contienen metadata.csv e imágenes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Carpeta de salida donde se guardarán las imágenes unificadas y el nuevo metadata.csv.",
    )
    parser.add_argument(
        "--images_subdir",
        type=str,
        default="",
        help="Subcarpeta opcional para las imágenes dentro de --output (ej. 'images'). Vacío = junto a metadata.csv.",
    )
    parser.add_argument(
        "--copy_mode",
        type=str,
        choices=["copy", "hardlink", "symlink"],
        default="copy",
        help="Modo de transferencia: 'copy' (default, seguro e independiente), 'hardlink' o 'symlink'.",
    )
    parser.add_argument(
        "--sort_by_time",
        action="store_true",
        help="Ordenar todos los frames cronológicamente por t_cap_ms.",
    )
    parser.add_argument(
        "--verify_sha256",
        action="store_true",
        help="Verificar el hash SHA-256 real de cada imagen contra metadata.csv y descartar corruptas.",
    )
    parser.add_argument(
        "--deduplicate_sha256",
        action="store_true",
        help="Omitir imágenes duplicadas con el mismo sha256.",
    )
    parser.add_argument(
        "--only_stabilized",
        action="store_true",
        help="Conservar únicamente frames con nav_status == STATIC_STABILIZED (descarta STATIC_SETTLING).",
    )
    parser.add_argument(
        "--exclude_unreliable",
        action="store_true",
        help="Descartar frames cuyo nav_status contenga UNRELIABLE.",
    )
    parser.add_argument(
        "--strict_columns",
        action="store_true",
        help="Mantener exactamente las 17 columnas originales sin agregar source_folder/orig_frame_id/orig_filename.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_folders(
        input_dirs=args.inputs,
        output_dir=args.output,
        images_subdir=args.images_subdir,
        copy_mode=args.copy_mode,
        sort_by_time=args.sort_by_time,
        verify_sha256=args.verify_sha256,
        deduplicate_sha256=args.deduplicate_sha256,
        only_stabilized=args.only_stabilized,
        exclude_unreliable=args.exclude_unreliable,
        strict_columns=args.strict_columns,
    )


if __name__ == "__main__":
    main()
