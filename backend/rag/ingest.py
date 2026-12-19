import hashlib
import json
import re
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]
POLICIES_DIR = BASE_DIR / "data" / "policies"
CHROMA_DIR = BASE_DIR / "backend" / "chroma_db"
MANIFEST_PATH = CHROMA_DIR / "manifest.json"
COLLECTION_NAME = "campus_policies"

DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 120

SECTION_RE = re.compile(r"^\s*(\d+\.|\#{1,3})\s+(.+?)\s*$")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_manifest(manifest: dict) -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_document_pages(file_path: Path) -> list[dict]:
    """Read a .txt or .pdf file into page dicts: [{'page': int, 'text': str}]."""
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return [{"page": 1, "text": file_path.read_text(encoding="utf-8")}]
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        return [
            {"page": idx + 1, "text": page.extract_text() or ""}
            for idx, page in enumerate(reader.pages)
        ]
    return []


def split_page_into_sections(text: str) -> list[tuple[str, str]]:
    """Split a page into (section_title, section_body) tuples."""
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    current_lines: list[str] = []

    for line in lines:
        match = SECTION_RE.match(line)
        if match:
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((current_title, body))
                current_lines = []
            current_title = f"{match.group(1)} {match.group(2)}".strip()
        else:
            current_lines.append(line)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_title, body))

    return sections or [("Overview", text.strip())]


def chunk_document(
    file_path: Path,
    version: int = 1,
    content_hash: str = "",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[str], list[dict], list[str]]:
    """Split a policy document into chunks with rich metadata (filename, page, section, doc ID, version)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    doc_id = f"doc_{file_path.stem}"
    pages = load_document_pages(file_path)

    chunks: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    chunk_idx = 0
    for page_obj in pages:
        page_num = page_obj["page"]
        raw_text = page_obj["text"].strip()
        if not raw_text:
            continue

        for section_title, section_body in split_page_into_sections(raw_text):
            section_text = f"{section_title}\n{section_body}".strip()
            for piece in splitter.split_text(section_text):
                chunks.append(piece)
                metadatas.append({
                    "source": file_path.name,
                    "filename": file_path.name,
                    "document_id": doc_id,
                    "page": page_num,
                    "section": section_title[:120],
                    "version": version,
                    "content_hash": content_hash[:16],
                    "chunk_index": chunk_idx,
                    "chunk_size": chunk_size,
                })
                ids.append(f"{doc_id}_v{version}_p{page_num}_c{chunk_idx}")
                chunk_idx += 1

    return chunks, metadatas, ids


def ingest_policies(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    force: bool = False,
) -> dict:
    """Incrementally ingest campus policy documents with SHA-256 versioning."""
    if not POLICIES_DIR.exists():
        raise FileNotFoundError(f"Policies folder not found: {POLICIES_DIR}")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    manifest = {} if force else _load_manifest()
    files = sorted(
        list(POLICIES_DIR.glob("*.txt")) + list(POLICIES_DIR.glob("*.pdf")),
        key=lambda p: p.name,
    )
    current_names = {f.name for f in files}

    if force:
        existing_ids = collection.get().get("ids", [])
        if existing_ids:
            collection.delete(ids=existing_ids)

    # Remove deleted files from ChromaDB and manifest
    deleted_files = [name for name in list(manifest.keys()) if name not in current_names]
    for name in deleted_files:
        old_ids = manifest[name].get("chunk_ids", [])
        if old_ids:
            collection.delete(ids=old_ids)
        del manifest[name]

    added_or_updated = 0
    skipped = 0
    all_new_chunks: list[str] = []
    all_new_metas: list[dict] = []
    all_new_ids: list[str] = []
    pending_manifest_updates: dict[str, dict] = {}

    for file_path in files:
        pages = load_document_pages(file_path)
        full_text = "\n".join(p["text"] for p in pages).strip()
        if not full_text:
            continue

        content_hash = _sha256_text(f"{chunk_size}:{chunk_overlap}:{full_text}")
        prev = manifest.get(file_path.name)

        if not force and prev and prev.get("content_hash") == content_hash:
            skipped += 1
            continue

        new_version = 1 if not prev else int(prev.get("version", 1)) + 1
        old_ids = prev.get("chunk_ids", []) if prev else []
        if old_ids:
            collection.delete(ids=old_ids)

        chunks, metas, ids = chunk_document(
            file_path=file_path,
            version=new_version,
            content_hash=content_hash,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_new_chunks.extend(chunks)
        all_new_metas.extend(metas)
        all_new_ids.extend(ids)
        pending_manifest_updates[file_path.name] = {
            "document_id": f"doc_{file_path.stem}",
            "version": new_version,
            "content_hash": content_hash,
            "chunk_size": chunk_size,
            "chunk_count": len(ids),
            "chunk_ids": ids,
        }
        added_or_updated += 1

    if all_new_chunks:
        print(f"Embedding {len(all_new_chunks)} chunks from {added_or_updated} changed file(s)...")
        embeddings_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        vectors = embeddings_model.embed_documents(all_new_chunks)
        collection.upsert(
            ids=all_new_ids,
            documents=all_new_chunks,
            embeddings=vectors,
            metadatas=all_new_metas,
        )
        manifest.update(pending_manifest_updates)

    _save_manifest(manifest)
    summary = {
        "total_files": len(files),
        "updated_files": added_or_updated,
        "skipped_files": skipped,
        "deleted_files": len(deleted_files),
        "new_chunks_embedded": len(all_new_chunks),
        "total_chunks_in_db": collection.count(),
        "chunk_size": chunk_size,
    }
    print(f"Ingestion complete: {summary}")
    return summary


if __name__ == "__main__":
    ingest_policies()
