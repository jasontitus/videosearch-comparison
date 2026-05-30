#!/usr/bin/env python3
"""Head-to-head: PE-Core L14 vs Qwen3-VL-Embedding 2B vs 8B on the video corpus.

Reuses the *registered* pipeline classes from app/pipelines, so the comparison
runs the exact same embedding code as the web app. Each model is loaded once
(videos are the inner loop) for efficient ingest + query encoding, then we run a
set of search queries and emit a markdown + JSON report.

Run:  .venv-gemma4/bin/python compare_qwen_pe.py
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

# Point at the project's pgvector container (host port 5433) before app imports.
os.environ.setdefault(
    "DATABASE_URL", "postgresql://videosearch:videosearch@localhost:5433/videosearch"
)

import numpy as np  # noqa: E402

from app.utils.mps_compat import apply_mps_patches  # noqa: E402

apply_mps_patches()

import app.pipelines  # noqa: E402,F401  (triggers @register)
from app.config import BASE_DIR, THUMBNAILS_DIR, VIDEOS_DIR, get_device  # noqa: E402
from app.database import Embedding, SessionLocal, Video, init_db  # noqa: E402
from app.pipelines.registry import clear_shared_models, get_pipeline  # noqa: E402
from app.utils.video import extract_frames_to_disk  # noqa: E402
from sqlalchemy import text as sql_text  # noqa: E402

FRAME_CACHE = BASE_DIR / ".frame_cache"

PIPELINES = ["pe_core", "qwen3vl_2b", "qwen3vl_8b"]
DISPLAY = {
    "pe_core": "PE-Core L14",
    "qwen3vl_2b": "Qwen3-VL-Embedding 2B",
    "qwen3vl_8b": "Qwen3-VL-Embedding 8B",
}

# Queries span simple objects (where CLIP-style PE-Core is strong) through
# compositional / semantic scenes (where a VLM embedder should pull ahead).
QUERIES = [
    "a police officer detaining a person",
    "a person being handcuffed",
    "a distressed family with young children",
    "people protesting in the street",
    "a politician or official speaking to the press",
    "a car driving on a city street",
    "someone recording video on a phone",
    "federal agents in tactical vests",
]

TOPK = 5


def banner(msg: str) -> None:
    print(f"\n{'=' * 72}\n  {msg}\n{'=' * 72}")


def memory_cleanup() -> None:
    clear_shared_models()
    gc.collect()
    try:
        import torch

        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.synchronize()
            torch.mps.empty_cache()
    except ImportError:
        pass


def get_frames(db, video_path: Path):
    """Return (video_id, frame_paths, thumb_paths, timestamps, duration), using
    cached frames when present, otherwise extracting (and caching) them."""
    filename = video_path.name
    stem = video_path.stem
    cached = FRAME_CACHE / stem

    frame_paths = sorted(cached.glob("*.jpg"), key=lambda p: float(p.stem)) if cached.exists() else []
    if frame_paths:
        timestamps = [float(p.stem) for p in frame_paths]
        thumb_paths = [f"{stem}/{p.name}" for p in frame_paths]
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps else 0.0
        cap.release()
        print(f"    {filename[:55]}: {len(frame_paths)} frames (cached)")
    else:
        t0 = time.perf_counter()
        frame_paths, thumb_paths, timestamps, duration = extract_frames_to_disk(
            str(video_path), FRAME_CACHE, THUMBNAILS_DIR, filename
        )
        print(
            f"    {filename[:55]}: {len(frame_paths)} frames extracted "
            f"in {time.perf_counter() - t0:.1f}s"
        )

    video = db.query(Video).filter_by(filename=filename).first()
    if not video:
        video = Video(filename=filename, duration=duration)
        db.add(video)
        db.commit()
    return video.id, frame_paths, thumb_paths, timestamps, duration


def main() -> None:
    banner("PE-Core  vs  Qwen3-VL-Embedding 2B  vs  8B")
    init_db()
    device = get_device()
    print(f"Device: {device}")

    db = SessionLocal()
    video_files = sorted(VIDEOS_DIR.glob("*.mp4"))
    if not video_files:
        print(f"No .mp4 files in {VIDEOS_DIR}")
        sys.exit(1)
    print(f"Corpus: {len(video_files)} videos")

    # --- Phase 1: frames for every video (shared across pipelines) ---
    banner("PHASE 1: Frame extraction")
    corpus = {}
    for vf in video_files:
        vid, fpaths, tpaths, ts, dur = get_frames(db, vf)
        corpus[vf.name] = {
            "video_id": vid, "frames": fpaths, "thumbs": tpaths,
            "timestamps": ts, "duration": dur,
        }
    total_frames = sum(len(v["frames"]) for v in corpus.values())
    total_duration = sum(v["duration"] for v in corpus.values())
    print(f"\n  {total_frames} frames across {total_duration:.0f}s of video")

    # --- Phase 2 + 3: per pipeline, load once → (re)ingest → encode queries ---
    report = {
        "device": device, "num_videos": len(video_files),
        "total_frames": total_frames, "total_video_seconds": round(total_duration, 1),
        "queries": QUERIES, "pipelines": {},
    }
    search_results = {}  # pname -> {query -> [rows]}

    for pname in PIPELINES:
        banner(f"{DISPLAY[pname]}  ({pname})")
        pipe = get_pipeline(pname, device=device)

        # Always re-ingest so every pipeline's throughput is measured on THIS
        # machine. Clear any prior rows for a clean insert.
        db.execute(
            sql_text("DELETE FROM embeddings WHERE pipeline_name = :n"), {"n": pname}
        )
        db.commit()

        t0 = time.perf_counter()
        pipe.ensure_loaded()
        load_secs = time.perf_counter() - t0
        print(f"  loaded in {load_secs:.1f}s")

        # Ingest (videos inner loop, model resident) -----------------------
        embed_secs = 0.0
        n_emb = 0
        dim = None
        for vname, v in corpus.items():
            t0 = time.perf_counter()
            results = pipe.embed_frames(v["frames"], v["timestamps"])
            embed_secs += time.perf_counter() - t0

            # map timestamp -> thumbnail
            ts_to_thumb = dict(zip(v["timestamps"], v["thumbs"]))
            for er in results:
                if dim is None:
                    dim = int(er.embedding.shape[0])
                db.add(Embedding(
                    video_id=v["video_id"], pipeline_name=pname,
                    timestamp_start=er.timestamp_start, timestamp_end=er.timestamp_end,
                    embedding=er.embedding.tolist(),
                    thumbnail_path=ts_to_thumb.get(er.timestamp_start),
                ))
            db.commit()
            n_emb += len(results)

        fps = n_emb / embed_secs if embed_secs else 0.0
        print(f"  {n_emb} embeddings (dim={dim}) in {embed_secs:.1f}s "
              f"→ {fps:.2f} frames/s ({embed_secs / n_emb * 1000:.0f} ms/frame)")
        report["pipelines"][pname] = {
            "display_name": DISPLAY[pname], "embedding_dim": dim,
            "embeddings": n_emb, "load_seconds": round(load_secs, 1),
            "embed_seconds": round(embed_secs, 1), "fps": round(fps, 3),
            "ms_per_frame": round(embed_secs / n_emb * 1000, 1) if n_emb else None,
        }

        # Encode + search every query while the model is resident -----------
        print("  running queries …")
        q_results = {}
        for q in QUERIES:
            qvec = pipe.embed_text(q)
            rows = db.execute(
                sql_text(
                    """
                    SELECT v.filename, e.timestamp_start, e.timestamp_end,
                           e.thumbnail_path,
                           1 - (e.embedding <=> :qvec ::vector) AS similarity
                    FROM embeddings e JOIN videos v ON v.id = e.video_id
                    WHERE e.pipeline_name = :pname
                    ORDER BY e.embedding <=> :qvec ::vector
                    LIMIT :k
                    """
                ),
                {"qvec": str(qvec.tolist()), "pname": pname, "k": TOPK},
            ).fetchall()
            q_results[q] = [
                {
                    "filename": r.filename,
                    "t_start": float(r.timestamp_start),
                    "t_end": float(r.timestamp_end) if r.timestamp_end else None,
                    "thumbnail": r.thumbnail_path,
                    "similarity": round(float(r.similarity), 4),
                }
                for r in rows
            ]
        search_results[pname] = q_results

        pipe.unload()
        memory_cleanup()

    db.close()
    report["search_results"] = search_results

    # --- Phase 4: write reports ---
    out_json = BASE_DIR / "qwen_vs_pecore.json"
    out_json.write_text(json.dumps(report, indent=2))
    write_markdown(report, BASE_DIR / "QWEN_VS_PECORE.md")
    print_console(report)
    print(f"\nReports written: {out_json.name}, QWEN_VS_PECORE.md")


def _short(fn: str, n: int = 38) -> str:
    fn = fn.replace(".mp4", "")
    return fn[:n]


def print_console(report: dict) -> None:
    banner("THROUGHPUT (this machine)")
    print(f"  {'Pipeline':<26}{'dim':>6}{'frames':>8}{'load s':>8}{'embed s':>9}{'fps':>8}{'ms/frame':>10}")
    print("  " + "-" * 73)
    for pname in PIPELINES:
        p = report["pipelines"][pname]
        print(f"  {p['display_name']:<26}{p['embedding_dim']:>6}{p['embeddings']:>8}"
              f"{p['load_seconds']:>8}{p['embed_seconds']:>9}{p['fps']:>8.2f}{p['ms_per_frame']:>10.0f}")

    banner("TOP RESULTS PER QUERY (rank 1)")
    for q in report["queries"]:
        print(f"\n  '{q}'")
        for pname in PIPELINES:
            top = report["search_results"][pname][q]
            if top:
                r = top[0]
                print(f"    {DISPLAY[pname]:<24} {r['similarity']:.3f}  "
                      f"t={r['t_start']:.0f}s  {_short(r['filename'])}")


def write_markdown(report: dict, path: Path) -> None:
    L = []
    L.append("# Qwen3-VL-Embedding vs PE-Core — Head-to-Head\n")
    L.append(f"**Device:** {report['device']} (Apple M1 Ultra)  ")
    L.append(f"**Corpus:** {report['num_videos']} videos, "
             f"{report['total_frames']} frames @1 FPS "
             f"({report['total_video_seconds']:.0f}s of video)\n")

    L.append("## Throughput\n")
    L.append("| Pipeline | Dim | Frames | Load (s) | Embed (s) | Frames/s | ms/frame |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for pname in PIPELINES:
        p = report["pipelines"][pname]
        L.append(f"| **{p['display_name']}** | {p['embedding_dim']} | {p['embeddings']} | "
                 f"{p['load_seconds']} | {p['embed_seconds']} | {p['fps']:.2f} | {p['ms_per_frame']:.0f} |")

    L.append("\n## Top result per query\n")
    L.append("| Query | " + " | ".join(DISPLAY[p] for p in PIPELINES) + " |")
    L.append("|---|" + "|".join(["---"] * len(PIPELINES)) + "|")
    for q in report["queries"]:
        cells = []
        for pname in PIPELINES:
            top = report["search_results"][pname][q]
            if top:
                r = top[0]
                cells.append(f"{r['similarity']:.3f} · t={r['t_start']:.0f}s · {_short(r['filename'], 22)}")
            else:
                cells.append("—")
        L.append(f"| {q} | " + " | ".join(cells) + " |")

    L.append("\n## Full top-5 per query\n")
    for q in report["queries"]:
        L.append(f"\n### {q}\n")
        for pname in PIPELINES:
            L.append(f"**{DISPLAY[pname]}**")
            for i, r in enumerate(report["search_results"][pname][q], 1):
                L.append(f"{i}. `{r['similarity']:.4f}`  t={r['t_start']:.0f}s  {_short(r['filename'], 50)}")
            L.append("")
    path.write_text("\n".join(L))


if __name__ == "__main__":
    main()
