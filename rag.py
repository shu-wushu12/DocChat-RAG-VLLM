"""检索 + 生成：同一个 OpenAI 兼容客户端，可切 DeepSeek API / 本地 vLLM。"""
import argparse

import chromadb
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from config import (COLLECTION, CHROMA_DIR, EMBED_DEVICE, EMBED_MODEL,
                    LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_PROVIDER,
                    LLM_TIMEOUT, LLM_MAX_OUTPUT_TOKENS, TOP_K)

_client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY or "EMPTY", timeout=LLM_TIMEOUT)
_embed = None
MAX_OUTPUT_TOKENS = LLM_MAX_OUTPUT_TOKENS
TEMPERATURE = 0.2


def embedder():
    global _embed
    if _embed is None:
        _embed = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)
    return _embed


def retrieve(question: str, k: int = TOP_K):                                  #把用户问题转成向量，再去 Chroma 向量库里找最相似的 k 条文本
    col = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION)
    vec = embedder().encode([question], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=vec, n_results=k)
    return [
        {
            "text": doc,
            "source": meta.get("source"),
            "filename": meta.get("filename"),
            "page": meta.get("page"),
            "chunk_index": meta.get("chunk_index"),
            "file_hash": meta.get("file_hash"),
            "distance": dist,
        }
        for doc, meta, dist in zip(
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
        )
    ]


SYSTEM = """你是私有文档知识库助手，必须遵守：
1) 只依据【资料】回答，不要使用资料以外的知识；
2) 资料中找不到答案时，直接回答“资料中没有找到相关信息”，不要编造；
3) 回答简洁、分点；每个关键结论后用 [编号] 标注出处；
4) 若资料之间互相矛盾，指出矛盾并分别给出出处;
5)只回答问题要求的内容，不主动追加无关建议;
6)简单问题用一句结论加必要理由；多部分问题逐项回答;
7)资料中只有相近场景、没有所问结论时，说明证据不足，不推断唯一答案;
8)保留原文中的“可能、建议、待确认”等限定语;
9)回答必须独立可读，不使用未解释的图示颜色或上下文指代;
10)证据不足时直接说明缺少什么，不再给出相近场景的替代建议；不要将条件性结论写成已知事实。"""



def build_messages(question: str, hits):
    blocks = [f"[{i}] 来源：{h['source']} 第{h['page']}页\n{h['text']}"
              for i, h in enumerate(hits, 1)]
    user = "【资料】\n" + "\n\n".join(blocks) + f"\n\n【问题】\n{question}"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]


def response_details(resp):
    """记录 API 结束状态；stop 只表示正常结束，不代表答案质量合格。"""
    choice = resp.choices[0] if resp.choices else None
    content = (choice.message.content or "").strip() if choice else ""
    reason = choice.finish_reason if choice else None
    usage = resp.usage.model_dump() if resp.usage is not None else None
    if not content:
        status = "empty_response"
    elif reason == "length":
        status = "truncated"
    elif reason == "stop":
        status = "ok"
    else:
        status = "incomplete"
    return {
        "generated_answer": content,
        "finish_reason": reason,
        "usage": usage,
        "status": status,
        "output_complete": bool(content) and reason == "stop",
    }


def answer_detailed(question: str, k: int = TOP_K):
    hits = retrieve(question, k)
    return generate_from_hits(question, hits)


def generate_from_hits(question, hits, max_tokens=MAX_OUTPUT_TOKENS,
                       system_prompt=SYSTEM, temperature=TEMPERATURE):
    """允许用保存的原始上下文复测生成，避免引入检索变化。"""
    if max_tokens <= 0:
        raise ValueError("max_tokens 必须为正整数")
    messages = build_messages(question, hits)
    messages[0]["content"] = system_prompt
    kwargs = {}
    if LLM_PROVIDER == "local" and "qwen3" in LLM_MODEL.lower():
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    resp = _client.chat.completions.create(
        model=LLM_MODEL, messages=messages,
        temperature=temperature, max_tokens=max_tokens, **kwargs,
    )
    return {**response_details(resp), "hits": hits}


def answer(question: str, k: int = TOP_K):
    result = answer_detailed(question, k)
    text = result["generated_answer"]
    if not text:
        text = "模型未返回有效回答，请重试。"
    elif not result["output_complete"]:
        text += "\n\n[本次回答未完整结束，请重试。]"
    return text, result["hits"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=None)
    ap.add_argument("--retrieve", action="store_true", help="只看检索结果")
    ap.add_argument("--k", type=int, default=TOP_K)
    args = ap.parse_args()
    q = args.question or input("问题：")

    if args.retrieve:
        for i, h in enumerate(retrieve(q, args.k), 1):
            print(f"[{i}] {h['source']} p{h['page']} dist={h['distance']:.3f}")
            print(h["text"][:200].replace("\n", " "), "\n")
    else:
        text, hits = answer(q, args.k)
        print(text)
        print("\n参考：", "、".join(f"[{i}] {h['source']}" for i, h in enumerate(hits, 1)))
