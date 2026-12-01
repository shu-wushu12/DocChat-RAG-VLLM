# DocChat：文档知识库问答（RAG）

一个用于学习的 Python 命令行 RAG 项目：读取文档、切分文本、生成向量、检索资料，并通过 OpenAI 兼容接口生成带来源编号的回答。

## 功能

- 支持 Markdown、UTF-8 TXT、带文字层的 PDF。
- Markdown 按标题、段落和完整表格行切分，块内保留标题路径。
- 使用 Sentence Transformers 和 Chroma 持久化索引。
- 支持 API 模型及本地 OpenAI 兼容服务。
- 保存来源相对路径、页码、块编号及文件哈希。
- 提供检索评测、生成评测、切分实验比较和输出截断重跑工具。

## 安装与运行

开发环境使用 Python 3.12。以下为 PowerShell 示例，在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env-example .env
```

在本地 `.env` 中填写 `LLM_API_KEY`。默认示例使用 DeepSeek 兼容接口，请按自己的账户配置模型名称和地址。不要上传 `.env`。

```powershell
# 首次运行可能需要下载 embedding 模型
.\.venv\Scripts\python.exe ingest.py

# 只检索，不调用生成 API
.\.venv\Scripts\python.exe rag.py "读书分享什么时候举行？" --retrieve

# 检索并生成回答（API 调用可能产生费用）
.\.venv\Scripts\python.exe rag.py "读书分享什么时候举行？"
```

默认采用 BAAI/bge-m3、Markdown 切分、Top-K=4、输出预算 1600 tokens。CPU 可运行，但模型下载和初始化需要时间、内存及磁盘空间。

`data/example.md` 是虚构示例，`qa-dev.json` 是与之配套的 6 道演示题。它们仅用于快速体验，不代表严谨的独立测试集。发布包不包含作者的原始课程笔记、真实环境配置或历史问答记录。

## 文档更新

Markdown 模式不会覆盖同名 collection；重复运行入库会报 collection 已存在。更新资料时创建一个新 collection，再通过同名配置查询：

```powershell
$env:RAG_COLLECTION = "docs_markdown_v2"
.\.venv\Scripts\python.exe ingest.py
.\.venv\Scripts\python.exe rag.py "读书分享什么时候举行？"
Remove-Item Env:RAG_COLLECTION
```

确认新索引后，在 `.env` 更新 `RAG_COLLECTION`。改变 embedding 模型必须重新入库，查询端与入库端要使用相同模型。

## 评测

```powershell
.\.venv\Scripts\python.exe eval_rag.py
.\.venv\Scripts\python.exe eval_answer.py
```

结果写入 `results/`。检索评测比较 Top-2/4/6，按来源、页码和原文精确匹配辅助评分；跨块证据或同义表述需要人工复核。生成评测固定 Top-K=4，保存实际回答、引用、结束原因、token 用量及待填写的 review 字段。

`answer_correct` 评价回答是否解决问题；`claims_supported` 评价事实是否由片段支持；`appropriately_refused` 评价证据不足时的拒答行为；`null` 表示未评或不适用。

输出预算包含提供方计入的推理 token；出现 `finish_reason=length` 时可只重跑相关题目，原报告不会被覆盖：

```powershell
.\.venv\Scripts\python.exe retry_length_answers.py results/你的报告.json --max-tokens 1600
```

该工具复用原报告的检索片段、提示词和温度，不重新检索。重跑仍存在采样波动。

## 切分对照实验

保持文档、embedding 模型、问题集及查询配置一致，只改变切分策略和 collection。字符模式会删除并重建指定 collection，请为实验使用独立名字。

```powershell
$env:RAG_COLLECTION = "experiment_character"
$env:RAG_CHUNK_STRATEGY = "character"
.\.venv\Scripts\python.exe ingest.py
.\.venv\Scripts\python.exe eval_rag.py --output-dir results/character

$env:RAG_COLLECTION = "experiment_markdown"
$env:RAG_CHUNK_STRATEGY = "markdown"
.\.venv\Scripts\python.exe ingest.py
.\.venv\Scripts\python.exe eval_rag.py --output-dir results/markdown

Remove-Item Env:RAG_COLLECTION
Remove-Item Env:RAG_CHUNK_STRATEGY

# 使用上面生成的实际文件名
.\.venv\Scripts\python.exe compare_retrieval.py results/character/报告.json results/markdown/报告.json
```

比较工具会核对题集哈希、文档哈希和 embedding 模型，并列出证据覆盖变化及上下文字符数。自动原文命中率不等于回答正确率。

## 文件结构

| 文件 | 用途 |
| --- | --- |
| `config.py` | 环境变量配置 |
| `ingest.py` / `markdown_chunks.py` | 文档导入与切分 |
| `rag.py` | 检索、生成及命令行入口 |
| `eval_rag.py` / `eval_answer.py` | 检索和生成评测 |
| `compare_retrieval.py` | 检索对照报告 |
| `retry_length_answers.py` | 截断记录重跑 |
| `data/example.md` / `qa-dev.json` | 公开示例及配套问题 |

## 已知限制与数据处理

- 学习项目，没有 Web 界面、多用户隔离或生产服务保障。
- 纯向量 Top-K 检索可能漏掉相关资料；没有混合检索、重排或校准后的距离门槛。
- 提示词不能保证答案正确或引用真实支持结论，需人工验收。
- PDF 页码为物理页；TXT、Markdown 页码统一为 1；不包含 OCR。
- 不支持增量索引同步；超长代码块或表格行可能超过切分目标长度。
- 使用云端模型时，问题和检索到的文档片段会发送给配置的 API 服务。
- 评测报告保存完整片段，并可能记录本地路径，因此 `results/` 默认忽略。
- `.gitignore` 只保护列出的默认路径；自定义数据和索引目录时需同步添加忽略规则。

代码与本发布包的虚构示例使用 MIT 许可证。第三方库、模型及 API 服务遵循各自条款；许可证不授予这些第三方资源的权利。
