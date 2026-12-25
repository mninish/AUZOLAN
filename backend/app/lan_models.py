from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path
from typing import Any

import httpx

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_slug(raw: str) -> str:
    slug = _SAFE_SLUG_RE.sub("-", raw.strip("/")).strip("-")
    return slug or "model"


def resolve_model_dir(slug: str) -> Path:
    clean = sanitize_slug(slug)
    base = MODELS_DIR.resolve()
    target = (MODELS_DIR / clean).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Invalid model slug path")
    return target


def list_local_models() -> list[dict[str, Any]]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for entry in sorted(MODELS_DIR.iterdir()):
        if not entry.is_dir():
            continue
        files = [p for p in entry.rglob("*") if p.is_file()]
        total_bytes = sum(p.stat().st_size for p in files)
        rel_names = [p.relative_to(entry).as_posix() for p in files]
        items.append(
            {
                "slug": entry.name,
                "lan_path": f"/models/{entry.name}",
                "file_count": len(files),
                "total_bytes": total_bytes,
                "has_config": "config.json" in rel_names,
                "has_onnx": any(name.endswith(".onnx") for name in rel_names),
                "files": rel_names[:40],
            }
        )
    return items


def _is_support_file(path: str) -> bool:
    lower = path.lower()
    return lower.endswith((".json", ".txt", ".model", ".tiktoken", ".wasm"))


def _is_onnx_file(path: str) -> bool:
    lower = path.lower()
    return lower.endswith(".onnx") or ".onnx_data" in lower


def _matches_dtype(path: str, dtype: str | None) -> bool:
    if not dtype:
        return True
    name = Path(path).name.lower()
    d = dtype.strip().lower()
    if d in ("q8", "int8", "uint8"):
        return any(tok in name for tok in ("quantized", "q8", "int8", "uint8"))
    if d in ("q4", "q4f16", "bnb4"):
        return "q4" in name or "bnb4" in name
    if d == "fp16":
        return "fp16" in name
    if d == "fp32":
        return not any(tok in name for tok in ("quantized", "q8", "q4", "int8", "uint8", "fp16", "bnb4"))
    return d in name


def _select_repo_files(entries: list[dict[str, Any]], dtype: str | None) -> list[dict[str, Any]]:
    support_files = [
        e for e in entries if e.get("type") == "file" and _is_support_file(e.get("path", ""))
    ]
    all_onnx = [
        e for e in entries if e.get("type") == "file" and _is_onnx_file(e.get("path", ""))
    ]
    matched_onnx = [e for e in all_onnx if _matches_dtype(e.get("path", ""), dtype)]
    chosen_onnx = matched_onnx if matched_onnx else all_onnx
    return support_files + chosen_onnx


async def mirror_hf_model(
    model_id: str,
    slug: str | None = None,
    revision: str = "main",
    dtype: str | None = "q8",
    progress_cb: Any | None = None,
) -> dict[str, Any]:
    """Download Hugging Face Transformers.js / ONNX files into local models/ directory for LAN serving."""
    target_slug = sanitize_slug(slug or model_id.replace("/", "--"))
    target_dir = resolve_model_dir(target_slug)
    target_dir.mkdir(parents=True, exist_ok=True)

    tree_url = f"https://huggingface.co/api/models/{model_id}/tree/{revision}?recursive=1"
    async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
        resp = await client.get(tree_url)
        resp.raise_for_status()
        entries = resp.json()

        files_to_fetch = _select_repo_files(entries, dtype=dtype)
        if not files_to_fetch or not any(_is_onnx_file(e.get("path", "")) for e in files_to_fetch):
            raise ValueError(f"No ONNX/config files found in Hugging Face repo '{model_id}'")

        total_files = len(files_to_fetch)
        downloaded_bytes = 0

        for idx, entry in enumerate(files_to_fetch, start=1):
            rel_path = entry["path"]
            dest = (target_dir / rel_path).resolve()
            if not dest.is_relative_to(target_dir.resolve()):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)

            # Skip if file already matches expected size
            expected_size = entry.get("size")
            if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
                downloaded_bytes += expected_size
                if progress_cb:
                    await progress_cb(idx, total_files, rel_path, downloaded_bytes)
                continue

            raw_url = f"https://huggingface.co/{model_id}/resolve/{revision}/{rel_path}"
            async with client.stream("GET", raw_url) as r:
                r.raise_for_status()
                with dest.open("wb") as fh:
                    async for chunk in r.aiter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)
                        downloaded_bytes += len(chunk)

            if progress_cb:
                await progress_cb(idx, total_files, rel_path, downloaded_bytes)
            await asyncio.sleep(0)

    return {
        "slug": target_slug,
        "lan_path": f"/models/{target_slug}",
        "model_id": model_id,
        "file_count": total_files,
        "total_bytes": downloaded_bytes,
        "files": [e["path"] for e in files_to_fetch],
    }


def save_uploaded_model_file(slug: str, rel_path: str, content: bytes) -> Path:
    target_dir = resolve_model_dir(slug)
    target_dir.mkdir(parents=True, exist_ok=True)
    clean_rel = rel_path.replace("\\", "/").lstrip("/")
    dest = (target_dir / clean_rel).resolve()
    if not dest.is_relative_to(target_dir.resolve()):
        raise ValueError("Invalid relative file path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    return dest


def delete_local_model(slug: str) -> str:
    target_dir = resolve_model_dir(slug)
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"Local model '{target_dir.name}' not found")
    shutil.rmtree(target_dir)
    return target_dir.name
