"""检索基线评测：原文精确匹配仅作辅助，未匹配项需要人工复核。"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


KS = (2, 4, 6)


def load_questions(path):
    with path.open(encoding="utf-8-sig") as stream:
        questions = json.load(stream)
    if not isinstance(questions, list) or not questions:
        raise ValueError("评测文件必须是非空 JSON 数组")
    ids = set()
    for q in questions:
        for field in ("id", "question", "answerable", "reference_answer", "evidence"):
            if field not in q:
                raise ValueError(f"题目缺少字段：{field}")
        if q["id"] in ids:
            raise ValueError(f"重复 ID：{q['id']}")
        ids.add(q["id"])
        if not isinstance(q["question"], str) or not q["question"].strip():
            raise ValueError(f"{q['id']}：问题不能为空")
        if not isinstance(q["answerable"], bool) or not isinstance(q["evidence"], list):
            raise ValueError(f"{q['id']}：answerable/evidence 类型错误")
        if q["answerable"] != bool(q["evidence"]):
            raise ValueError(f"{q['id']}：有答案题须提供证据，无答案题应留空")
        for e in q["evidence"]:
            if not isinstance(e.get("quote"), str) or not e["quote"].strip():
                raise ValueError(f"{q['id']}：证据原文不能为空")
            if not e.get("source") or not isinstance(e.get("page"), int):
                raise ValueError(f"{q['id']}：证据须包含 source 和整数 page")
    return questions


def evaluate_coverage(evidence, hits, k):
    """同来源、同页且一个命中块包含完整 quote 才计作自动命中。"""
    matches = []
    for index, e in enumerate(evidence, 1):
        ranks = [
            rank for rank, hit in enumerate(hits[:k], 1)
            if hit.get("source") == e["source"]
            and hit.get("page") == e["page"]
            and e["quote"] in (hit.get("text") or "")
        ]
        matches.append({"evidence_index": index, "matched_ranks": ranks})
    count = sum(bool(m["matched_ranks"]) for m in matches)
    return {
        "returned_hits": len(hits[:k]),
        "evidence_total": len(evidence),
        "matched_evidence_count": count,
        "coverage": count / len(evidence) if evidence else None,
        "any_evidence_found": bool(count) if evidence else None,
        "all_evidence_found": count == len(evidence) if evidence else None,
        "matches": matches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("qa-dev.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    questions = load_questions(args.input)

    # 延迟加载模型依赖；这里只调用 retrieve，不调用生成模型。
    from rag import retrieve
    from config import CHROMA_DIR, COLLECTION, EMBED_MODEL
    import chromadb
    import hashlib
    collection = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION)
    indexed = collection.get(include=["documents", "metadatas"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output_dir / f"retrieval_{stamp}.json"
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input.resolve()),
        "dataset_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "config": {"chroma_dir": CHROMA_DIR, "collection": COLLECTION,
                   "embed_model": EMBED_MODEL, "retrieve_k": 6, "evaluated_k": list(KS),
                   "collection_metadata": collection.metadata,
                   "indexed_chunks": len(indexed["ids"]),
                   "max_chunk_chars": max((len(t) for t in indexed["documents"]), default=0),
                   "source_hashes": sorted({(m.get("source"), m.get("file_hash")) for m in indexed["metadatas"]})},
        "matching_rule": "同来源、同页、单块包含完整原文；跨块或其他有效证据需人工复核。无答案题覆盖率不适用。",
        "results": [],
    }
    for index, q in enumerate(questions, 1):
        print(f"[{index}/{len(questions)}] {q['id']}", flush=True)
        error = None
        try:
            hits = retrieve(q["question"], k=6)
        except Exception as exc:
            hits = []
            error = f"{type(exc).__name__}: {exc}"
            print(f"  检索失败：{error}", flush=True)
        report["results"].append({
            **q,
            "status": "error" if error else "ok",
            "error": error,
            "hits": hits,
            "context_chars": {str(k): sum(len(h["text"]) for h in hits[:k]) for k in KS},
            "automatic": {
                str(k): evaluate_coverage(q["evidence"], hits, k) if not error else None
                for k in KS
            },
            "review": {
                str(k): {"any_evidence_found": None, "all_evidence_found": None,
                         "context_sufficient_to_answer": None, "notes": ""}
                for k in KS
            },
        })
        # 每题落盘，后续中断也能保留已经完成的结果。
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    successful = [r for r in report["results"] if r["status"] == "ok" and r["answerable"]]
    report["summary"] = {
        "questions": len(questions),
        "errors": sum(r["status"] == "error" for r in report["results"]),
        "successful_answerable_questions": len(successful),
        "by_k": {
            str(k): {
                "any_evidence_rate": sum(r["automatic"][str(k)]["any_evidence_found"] for r in successful) / len(successful) if successful else None,
                "all_evidence_rate": sum(r["automatic"][str(k)]["all_evidence_found"] for r in successful) / len(successful) if successful else None,
            } for k in KS
        },
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"结果已保存：{output.resolve()}")
    if report["summary"]["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
