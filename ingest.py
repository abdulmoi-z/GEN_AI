import os
import re
from pathlib import Path
from typing import Any

import fitz
import pdfplumber
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


def detect_chapter(text: str, current_chapter: str) -> str:
    """Detect a chapter or section heading on a page, or keep the last seen heading."""
    for line in text.splitlines():
        cleaned = " ".join(line.split()).strip()
        if re.match(r"^(CHAPTER|Chapter)\s+(\d+|[IVXLCDM]+)[\s:\.-]+", cleaned):
            return cleaned[:120]
    return current_chapter


def rows_to_markdown(table: list[list[Any]]) -> tuple[str, bool]:
    """Convert extracted table rows into Markdown and flag potential extraction issues."""
    cleaned_rows: list[list[str]] = []
    for row in table:
        if not row:
            continue
        cells = [" ".join(str(cell or "").split()).strip() for cell in row]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return "", True

    col_counts = {len(r) for r in cleaned_rows}
    max_cols = max(col_counts)
    needs_review = len(col_counts) > 1 or max_cols < 2

    padded_rows = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = padded_rows[0]
    body = padded_rows[1:]

    empty_ratio = sum(1 for r in body for c in r if not c) / max(1, len(body) * max_cols)
    if empty_ratio > 0.45:
        needs_review = True

    md_lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]
    for r in body:
        md_lines.append("| " + " | ".join(r) + " |")

    return "\n".join(md_lines), needs_review


def run_ingestion(
    pdf_path: str,
    chroma_dir: str,
    collection_name: str,
    embedding_model_name: str,
) -> dict[str, Any]:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found at: {path}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    text_docs: list[Document] = []
    table_docs: list[Document] = []
    review_pages: list[int] = []
    current_chapter = "General / Front Matter"

    fitz_doc = fitz.open(str(path))
    total_pages = len(fitz_doc)

    with pdfplumber.open(str(path)) as plumber_doc:
        for idx in range(total_pages):
            page_num = idx + 1
            page_text = fitz_doc[idx].get_text("text") or ""
            current_chapter = detect_chapter(page_text, current_chapter)

            if page_text.strip():
                split_texts = splitter.split_text(page_text)
                for chunk_idx, chunk in enumerate(split_texts):
                    text_docs.append(
                        Document(
                            page_content=chunk,
                            metadata={
                                "source": path.name,
                                "page": page_num,
                                "chapter": current_chapter,
                                "chunk_type": "text",
                                "chunk_index": chunk_idx,
                            },
                        )
                    )

            plumber_page = plumber_doc.pages[idx]
            raw_tables = plumber_page.extract_tables() or []
            page_flagged = False

            for t_idx, raw_table in enumerate(raw_tables):
                md_table, flagged = rows_to_markdown(raw_table)
                if flagged:
                    page_flagged = True
                if md_table:
                    table_docs.append(
                        Document(
                            page_content=f"Chapter: {current_chapter} | Page: {page_num}\n{md_table}",
                            metadata={
                                "source": path.name,
                                "page": page_num,
                                "chapter": current_chapter,
                                "chunk_type": "table",
                                "table_index": t_idx,
                                "needs_review": flagged,
                            },
                        )
                    )

            if page_flagged:
                review_pages.append(page_num)

    fitz_doc.close()

    all_docs = text_docs + table_docs
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )
    # Clear old items if re-ingesting so chunks do not duplicate
    existing_ids = vectorstore.get().get("ids", [])
    if existing_ids:
        vectorstore.delete(ids=existing_ids)

    if all_docs:
        vectorstore.add_documents(all_docs)

    summary = {
        "pages_processed": total_pages,
        "text_chunks": len(text_docs),
        "table_chunks": len(table_docs),
        "pages_needing_review": review_pages,
    }
    return summary


def main() -> None:
    pdf_path = os.getenv("PDF_PATH", "data/raw/hies_2024_25_social_report.pdf")
    chroma_dir = os.getenv("CHROMA_DIR", "data/chroma")
    collection_name = os.getenv("CHROMA_COLLECTION", "knowledge_chunks")
    embedding_model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    summary = run_ingestion(pdf_path, chroma_dir, collection_name, embedding_model)
    print("=== Ingestion Summary ===")
    print(f"Pages processed: {summary['pages_processed']}")
    print(f"Text chunks created: {summary['text_chunks']}")
    print(f"Table chunks created: {summary['table_chunks']}")
    print(f"Pages needing manual table review: {summary['pages_needing_review']}")


if __name__ == "__main__":
    main()