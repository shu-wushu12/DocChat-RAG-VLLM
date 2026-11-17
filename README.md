# DocChat-AMD-Instinct-MI300X-RAG-VLLM-
DocChat 是一套可一键部署的私有文档知识库问答服务。用户把 PDF、Markdown、网页等资料上传后，系统自动完成清洗切块、向量化并建立索引，然后通过 RAG 检索，结合大模型生成带原文引用来源的回答，从而避免通用大模型的“幻觉”，并保证私有数据不出企业内网。  项目运行在 AMD ROCm 软件栈上：推理引擎使用 vLLM，模型为 Qwen3-8B，部署在 AMD Instinct MI300X（192 GB HBM3） 单卡上；同时完成端到端容器化与推理性能压测，产出一份可复现的选型与优化数据。
