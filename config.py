"""全局配置：所有项都可以用环境变量覆盖（.env 或系统环境变量）。"""
import os

from dotenv import load_dotenv

load_dotenv()

# ---- 数据与索引 ----
DATA_DIR = os.environ.get("RAG_DATA_DIR", "data")
CHROMA_DIR = os.environ.get("RAG_CHROMA_DIR", "chroma_db")
COLLECTION = os.environ.get("RAG_COLLECTION", "docs_markdown_v1")
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-m3")
EMBED_DEVICE = os.environ.get("RAG_EMBED_DEVICE", "cpu")
TOP_K = int(os.environ.get("RAG_TOP_K", "4"))
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "80"))
CHUNK_STRATEGY = os.environ.get("RAG_CHUNK_STRATEGY", "markdown")

# ---- 大模型：api = DeepSeek 云端；local = 本地 vLLM ----
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "api")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "") or os.environ.get("DEEPSEEK_API_KEY", "")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "120"))
LLM_MAX_OUTPUT_TOKENS = int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", "1600"))
if LLM_MAX_OUTPUT_TOKENS <= 0:
    raise ValueError("LLM_MAX_OUTPUT_TOKENS 必须为正整数")

if LLM_PROVIDER == "local":
    LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3-4b")
    LLM_API_KEY = LLM_API_KEY or "EMPTY"
else:
    LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1")
    LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash")
