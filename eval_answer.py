import json
import time
from datetime import datetime, timezone
from pathlib import Path

from eval_rag import load_questions
from rag import answer_detailed, SYSTEM, MAX_OUTPUT_TOKENS, TEMPERATURE
from config import LLM_MODEL, LLM_PROVIDER, EMBED_MODEL, COLLECTION, CHROMA_DIR


def main():
    questions = load_questions(Path("qa-dev.json"))
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = output_dir / f"answers_{stamp}.json"

    report = {
        "config": {
            "collection": COLLECTION,
            "chroma_dir": CHROMA_DIR,
            "k": 4,
            "llm_provider": LLM_PROVIDER,
            "llm_model": LLM_MODEL,
            "embed_model": EMBED_MODEL,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "system_prompt": SYSTEM,
        },
        "results": [],
    }

    for index, question in enumerate(questions, 1):
        print(f"[{index}/{len(questions)}] {question['id']}", flush=True)
        start = time.perf_counter()
        generated_answer = None
        hits = []
        error = None
        details = {
            "status": "error", "finish_reason": None,
            "usage": None, "output_complete": False,
        }

        try:
            details = answer_detailed(
                question["question"], k=4
            )
            generated_answer = details["generated_answer"]
            hits = details["hits"]
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        report["results"].append({
            **question,
            "status": "error" if error else details["status"],
            "error": error,
            "finish_reason": details["finish_reason"],
            "usage": details["usage"],
            "output_complete": details["output_complete"],
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "generated_answer": generated_answer,
            "hits": hits,
            "review": {
                "context_sufficient_to_answer": None,
                "answer_correct": None,
                "claims_supported": None,
                "citations_correct": None,
                "appropriately_refused": None,
                "concise_and_relevant": None,
                "self_contained": None,
                "notes": "",
            },
        })

        # 每题保存，保留已经完成的结果。
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    errors = sum(r["status"] == "error" for r in report["results"])
    incomplete = sum(r["status"] not in ("ok", "error") for r in report["results"])
    report["summary"] = {"questions": len(questions), "errors": errors,
                         "incomplete_outputs": incomplete}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{len(questions)} 题，{errors} 题运行失败，{incomplete} 题输出不完整")
    print(f"结果：{output.resolve()}")


if __name__ == "__main__":
    main()
