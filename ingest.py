import os
import torch
import hashlib
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from markdown_chunks import split_markdown

from config import (CHROMA_DIR, COLLECTION, DATA_DIR, CHUNK_OVERLAP,
                    CHUNK_SIZE, CHUNK_STRATEGY, EMBED_DEVICE, EMBED_MODEL)

SUFFIXES = {".pdf", ".txt", ".md"}

EMBED_BATCH = int(os.environ.get("RAG_EMBED_BATCH", "8"))
EMBED_MAXLEN = int(os.environ.get("RAG_EMBED_MAXLEN", "1024"))

def read_pages(path: Path):       #统一读取 PDF 文件和普通文本文件的内容，并按页（或整篇）逐块产出
    if path.suffix.lower() == ".pdf":
        for i, page in enumerate(PdfReader(str(path)).pages, start=1):
            yield i, page.extract_text() or ""
    else:
        yield 1, path.read_text(encoding="utf-8", errors="ignore")


def clean(text: str) -> str:     #去掉每行首尾空白，并删除所有空行。
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def split_text(text: str, size: int, overlap: int):          #文本切块
    """按字符切。中文别用空格分词，按字符+标点切最稳。"""
    text = clean(text)
    step = max(1, size - overlap)
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += step
    return [c for c in chunks if len(c.strip()) >= 20]  # 丢掉碎片


def main():
    if CHUNK_STRATEGY not in {"character", "markdown"}:
        raise ValueError("RAG_CHUNK_STRATEGY 必须为 character 或 markdown")
    data_root = Path(DATA_DIR).resolve()
    docs = sorted(
        p for p in data_root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUFFIXES
    )
    if not docs:
        raise SystemExit(f"{DATA_DIR} 里没有 PDF/TXT/MD 文件")

    torch.set_num_threads(8)
    embed = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)
    embed.max_seq_length = EMBED_MAXLEN
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if CHUNK_STRATEGY == "character":
        existing = {c.name for c in client.list_collections()}
        if COLLECTION in existing:
            client.delete_collection(COLLECTION)
    # Markdown 实验采用 create-only，已存在即报错，防止误删基线或实验。
    col = client.create_collection(COLLECTION, metadata={
        "hnsw:space": "cosine", "chunk_strategy": CHUNK_STRATEGY,
        "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
        "embed_model": EMBED_MODEL, "embed_maxlen": EMBED_MAXLEN,
    })

    total = 0
    for path in tqdm(docs, desc="文件"):
        relative_path = path.relative_to(data_root).as_posix()
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        ids, texts, metas = [], [], []
        for page, raw in read_pages(path):
            splitter = split_markdown if CHUNK_STRATEGY == "markdown" and path.suffix.lower() == ".md" else split_text
            for i, piece in enumerate(
                splitter(raw, CHUNK_SIZE, CHUNK_OVERLAP)
            ):
                key = f"{relative_path}:{file_hash}:{page}:{i}"
                ids.append(
                    hashlib.sha256(key.encode("utf-8")).hexdigest()
                )
                texts.append(piece)
                metas.append({
                    "source": relative_path,
                    "filename": path.name,
                    "page": page,
                    "chunk_index": i,
                    "file_hash": file_hash,
                })
        for s in range(0, len(texts), EMBED_BATCH):
            vecs = embed.encode(texts[s:s + EMBED_BATCH], normalize_embeddings=True).tolist()
            col.add(ids=ids[s:s + EMBED_BATCH], embeddings=vecs,
                    documents=texts[s:s + EMBED_BATCH], metadatas=metas[s:s + EMBED_BATCH])
        total += len(texts)
        print(f"{path.name}: {len(texts)} 块")

    print(f"完成：{len(docs)} 个文件，{total} 块，索引在 {CHROMA_DIR}")


if __name__ == "__main__":
    main()
