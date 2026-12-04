"""Render every final submission PDF page and build visual-QA contact sheets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path


DOCUMENTS = {
    "paper": "main.pdf",
    "supplement": "supplement.pdf",
    "checklist": "ReproducibilityChecklist_filled.pdf",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png_dimensions(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"not a valid PNG header: {path}")
    return struct.unpack(">II", header[16:24])


def page_number(path: Path) -> int:
    match = re.search(r"-(\d+)\.png$", path.name)
    if not match:
        raise ValueError(f"unexpected rendered-page name: {path.name}")
    return int(match.group(1))


def pdf_page_count(path: Path) -> int:
    proc = subprocess.run(["pdfinfo", str(path)], check=True, text=True, capture_output=True)
    match = re.search(r"^Pages:\s+(\d+)\s*$", proc.stdout, re.MULTILINE)
    if not match:
        raise ValueError(f"pdfinfo did not report page count for {path}")
    return int(match.group(1))


def render(paper_dir: Path, output_dir: Path, manifest_path: Path, *, dpi: int = 144) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"refusing stale visual output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    records = []
    for label, filename in DOCUMENTS.items():
        pdf = paper_dir / filename
        if not pdf.is_file():
            raise FileNotFoundError(pdf)
        expected_pages = pdf_page_count(pdf)
        page_dir = output_dir / label
        page_dir.mkdir()
        prefix = page_dir / "page"
        subprocess.run(["pdftoppm", "-png", "-r", str(dpi), str(pdf), str(prefix)], check=True)
        pages = sorted(page_dir.glob("page-*.png"), key=page_number)
        if len(pages) != expected_pages:
            raise ValueError(f"rendered page mismatch for {filename}: {len(pages)}/{expected_pages}")
        page_records = []
        for index, page in enumerate(pages, start=1):
            if page_number(page) != index:
                raise ValueError(f"non-contiguous rendered pages for {filename}")
            width, height = png_dimensions(page)
            if min(width, height) < 800:
                raise ValueError(f"rendered page is too small for visual QA: {page} ({width}x{height})")
            page_records.append({
                "page": index,
                "path": str(page.relative_to(output_dir)),
                "width": width,
                "height": height,
                "sha256": sha256(page),
            })
        contact = output_dir / f"{label}_contact_sheet.png"
        subprocess.run([
            "montage", *[str(page) for page in pages], "-thumbnail", "1000x",
            "-tile", "2x", "-geometry", "+12+12", str(contact),
        ], check=True)
        contact_width, contact_height = png_dimensions(contact)
        records.append({
            "label": label,
            "pdf": filename,
            "pdf_sha256": sha256(pdf),
            "pdf_pages": expected_pages,
            "rendered_pages": page_records,
            "contact_sheet": {
                "path": str(contact.relative_to(output_dir)),
                "width": contact_width,
                "height": contact_height,
                "sha256": sha256(contact),
            },
        })
    payload = {
        "status": "all_submission_pages_rendered_for_manual_visual_qa",
        "dpi": dpi,
        "document_count": len(records),
        "documents": records,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=144)
    args = parser.parse_args()
    payload = render(args.paper_dir, args.output_dir, args.manifest, dpi=args.dpi)
    print(json.dumps({
        "status": payload["status"],
        "documents": {item["label"]: item["pdf_pages"] for item in payload["documents"]},
    }, sort_keys=True))


if __name__ == "__main__":
    main()