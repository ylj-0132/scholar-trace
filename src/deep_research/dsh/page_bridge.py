"""Read the validated page list passed by the DSH workflow."""
import json
import sys
from pathlib import Path

from deep_research.paper_reading import extract_pdf_pages, render_pdf_pages


def read_pages(pdf, allowed, pages, *, render=render_pdf_pages, extract=extract_pdf_pages):
    if (not isinstance(pages, list) or not pages
            or any(type(page) is not int or page not in allowed for page in pages)
            or len(set(pages)) != len(pages)):
        raise ValueError("pages must be distinct integers from the task's allowed pages")
    text = {p.page_number: p.text for p in extract(pdf) if p.page_number in pages}
    if any(page not in text for page in pages):
        raise ValueError("selected page is missing from the PDF")
    images = render(pdf, pages)
    blocks = []
    for page in pages:
        prefix, data = images[page].split(",", 1)
        if prefix != "data:image/png;base64" or not data:
            raise ValueError("page renderer did not return a PNG")
        blocks.extend([
            {"type": "text", "text": f"PDF page {page}\n{text[page]}"},
            {"type": "image", "mimeType": "image/png", "data": data},
        ])
    return blocks


if __name__ == "__main__":
    pages = [int(page) for page in sys.argv[2:]]
    print(json.dumps(read_pages(Path(sys.argv[1]), set(pages), pages)))
