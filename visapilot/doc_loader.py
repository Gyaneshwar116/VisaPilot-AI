"""Load and parse official visa PDFs into Markdown with standardized metadata."""

from pathlib import Path
from langchain_pymupdf4llm import PyMuPDF4LLMLoader

from visapilot.config import DATA_DIR
from visapilot.constants import (
    CATEGORY_HINTS,
    COUNTRIES,
    META_AUTHORITY,
    META_COUNTRY,
    META_PAGE_NUMBER,
    META_SOURCE_FILE,
    META_VISA_CATEGORY,
    VISA_CATEGORY_GENERAL,
)


def detect_visa_category(filename: str) -> str:
    """Detect visa category from the PDF filename."""
    name = filename.lower()

    for category, keywords in CATEGORY_HINTS.items():
        if any(word.lower() in name for word in keywords):
            return category

    return VISA_CATEGORY_GENERAL


def load_all_documents(data_dir: str = DATA_DIR) -> list:
    """Load and parse all PDFs from USA, UK, and Australia."""
    all_docs = []
    loaded_pdfs = 0
    failed_pdfs = 0

    base_dir = Path(data_dir)

    for country, info in COUNTRIES.items():
        country_dir = base_dir / country

        if not country_dir.exists():
            print(f"[WARNING] Folder not found: {country_dir}")
            continue

        pdf_files = sorted(country_dir.glob("*.pdf"))
        print(f"\n[{country.upper()}] Found {len(pdf_files)} PDF(s)")

        for pdf_file in pdf_files:
            category = detect_visa_category(pdf_file.name)

            try:
                print(f"  Processing: {pdf_file.name}", flush=True)

                # Try fast text extraction first (no OCR)
                loader = PyMuPDF4LLMLoader(
                    str(pdf_file),
                    mode="page",
                    use_ocr=False,
                )
                pages = loader.load()

                # Retry with OCR only if no selectable text was found
                if not any(doc.page_content and doc.page_content.strip() for doc in pages):
                    print(
                        f"  No selectable text -> retrying with OCR: {pdf_file.name}",
                        flush=True,
                    )
                    loader = PyMuPDF4LLMLoader(
                        str(pdf_file),
                        mode="page",
                        use_ocr=True,
                    )
                    pages = loader.load()

                valid_pages = []

                for idx, doc in enumerate(pages):
                    if not doc.page_content or not doc.page_content.strip():
                        continue

                    metadata = dict(doc.metadata or {})
                    raw_page = metadata.get("page", idx)
                    page_num = int(raw_page) + 1

                    metadata.update({
                        META_COUNTRY: country,
                        META_VISA_CATEGORY: category,
                        META_AUTHORITY: info["authority"],
                        META_SOURCE_FILE: pdf_file.name,
                        META_PAGE_NUMBER: page_num,
                    })

                    doc.metadata = metadata
                    valid_pages.append(doc)

                if valid_pages:
                    loaded_pdfs += 1
                    all_docs.extend(valid_pages)
                    print(
                        f"  OK | {pdf_file.name} "
                        f"[{category}] -> {len(valid_pages)} pages"
                    )
                else:
                    print(
                        f"  WARNING | {pdf_file.name} "
                        "-> No text extracted"
                    )

            except Exception as err:
                failed_pdfs += 1
                print(f"  ERROR | {pdf_file.name}: {err}")

    print("\n" + "=" * 45)
    print("DOCUMENT LOADING SUMMARY")
    print("=" * 45)
    print(f"PDFs loaded: {loaded_pdfs}")
    print(f"PDFs failed: {failed_pdfs}")
    print(f"Total pages parsed: {len(all_docs)}")

    return all_docs


if __name__ == "__main__":
    docs = load_all_documents()

    if docs:
        print("\nSample metadata:", docs[0].metadata)
        print("\nSample content:", docs[0].page_content[:500])