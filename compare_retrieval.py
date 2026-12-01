"""比较两份检索报告；自动原文覆盖不等同于人工可回答率。"""
import argparse
import json
from pathlib import Path


def compare(before, after):
    if before.get("dataset_sha256") != after.get("dataset_sha256"):
        raise ValueError("评测集不一致")
    for key in ("embed_model", "source_hashes", "retrieve_k"):
        if before["config"][key] != after["config"][key]:
            raise ValueError(f"实验变量不一致：{key}")
    old = {r["id"]: r for r in before["results"]}
    new = {r["id"]: r for r in after["results"]}
    if old.keys() != new.keys():
        raise ValueError("题目 ID 不一致")
    if any(r["status"] != "ok" for r in list(old.values()) + list(new.values())):
        raise ValueError("存在检索错误，先处理错误再比较")
    answerable = [qid for qid in old if old[qid]["answerable"]]
    report = {
        "metric": "同源同页单块包含完整quote；不是生成正确率，也不是人工可回答率",
        "baseline_config": before["config"], "experiment_config": after["config"],
        "answerable_questions": len(answerable), "by_k": {}, "per_question": [],
    }
    for k in ("2", "4", "6"):
        def found(data, qid):
            return data[qid]["automatic"][k]["all_evidence_found"]
        report["by_k"][k] = {
            "baseline_all_evidence_count": sum(found(old, q) for q in answerable),
            "experiment_all_evidence_count": sum(found(new, q) for q in answerable),
            "improved_ids": [q for q in answerable if not found(old, q) and found(new, q)],
            "regressed_ids": [q for q in answerable if found(old, q) and not found(new, q)],
            "baseline_mean_context_chars": sum(r["context_chars"][k] for r in old.values()) / len(old),
            "experiment_mean_context_chars": sum(r["context_chars"][k] for r in new.values()) / len(new),
        }
    for qid in old:
        report["per_question"].append({
            "id": qid, "question": old[qid]["question"],
            "baseline": old[qid]["automatic"], "experiment": new[qid]["automatic"],
            "review": {"baseline_sufficient": None, "experiment_sufficient": None, "notes": ""},
        })
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/comparison_markdown_v1.json"))
    args = parser.parse_args()
    report = compare(json.loads(args.baseline.read_text(encoding="utf-8-sig")),
                     json.loads(args.experiment.read_text(encoding="utf-8-sig")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["by_k"], ensure_ascii=False, indent=2))
