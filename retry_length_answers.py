"""只重跑报告中 finish_reason=length 的记录，复用原始 hits 和提示词。"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from config import LLM_MODEL, LLM_PROVIDER, LLM_MAX_OUTPUT_TOKENS
from rag import generate_from_hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--max-tokens", type=int, default=LLM_MAX_OUTPUT_TOKENS)
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens 必须为正整数")
    original = json.loads(args.source.read_text(encoding="utf-8-sig"))
    config = original["config"]
    if not config.get("collection"):
        raise ValueError("原报告缺少 collection，需先确认并补标")
    if config["llm_model"] != LLM_MODEL or config["llm_provider"] != LLM_PROVIDER:
        raise ValueError("当前模型或提供方与原报告不一致")
    selected = [r for r in original["results"] if r.get("finish_reason") == "length"]
    if not selected:
        print("没有 length 记录，无需调用模型。")
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.source.parent / f"retry_length_{config['collection']}_{stamp}.json"
    report = {
        "source_report": str(args.source.resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "只改变输出预算，复用原报告的上下文、提示词及温度；独立采样仍可能波动。",
        "config": {**config, "max_tokens": args.max_tokens},
        "results": [],
    }
    for previous in selected:
        print(f"重跑 {previous['id']}，预算 {args.max_tokens}", flush=True)
        start = time.perf_counter()
        row = {key: previous[key] for key in
               ("id", "split", "question", "answerable", "reference_answer", "evidence") if key in previous}
        row.update({"hits": previous["hits"], "error": None})
        try:
            row.update(generate_from_hits(previous["question"], previous["hits"],
                       max_tokens=args.max_tokens, system_prompt=config["system_prompt"],
                       temperature=config["temperature"]))
        except Exception as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}",
                       generated_answer=None, finish_reason=None, usage=None, output_complete=False)
        row["elapsed_seconds"] = round(time.perf_counter() - start, 3)
        row["previous"] = {"max_tokens": config["max_tokens"],
                           "finish_reason": previous["finish_reason"], "usage": previous.get("usage")}
        row["review"] = {key: "" if key == "notes" else None for key in previous["review"]}
        report["results"].append(row)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{row['id']}: {row['status']}, finish_reason={row['finish_reason']}", flush=True)
    report["summary"] = {
        "questions": len(selected),
        "errors": sum(r["status"] == "error" for r in report["results"]),
        "incomplete_outputs": sum(not r["output_complete"] for r in report["results"]),
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果：{output.resolve()}")
    if report["summary"]["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
