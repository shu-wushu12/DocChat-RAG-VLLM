"""Markdown 结构切分：标题路径、段落、完整表格行和代码围栏。"""
import re


def split_markdown(text, size=500, overlap=80):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("须满足 size > 0 且 0 <= overlap < size")
    sections, headings, lines = [], [], []
    fence = None
    for line in text.splitlines():
        marker = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        heading = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line) if fence is None else None
        if heading:
            if lines:
                sections.append((list(headings), lines))
            level = len(heading[1])
            headings = [(n, title) for n, title in headings if n < level]
            headings.append((level, heading[2]))
            lines = []
        else:
            lines.append(line)
        if marker:
            token = marker[1]
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
    if lines:
        sections.append((list(headings), lines))

    result = []
    for heading_path, section in sections:
        prefix = "\n".join("#" * n + " " + title for n, title in heading_path)
        budget = max(1, size - len(prefix) - 1)
        blocks = []
        i = 0
        while i < len(section):
            line = section[i].strip()
            if not line or re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", line):
                i += 1
                continue
            marker = re.match(r"^(`{3,}|~{3,})", line)
            if marker:
                block = [line]
                token = marker[1]
                i += 1
                while i < len(section):
                    current = section[i].rstrip()
                    block.append(current)
                    i += 1
                    if re.fullmatch(re.escape(token[0]) + "{" + str(len(token)) + ",}\\s*", current.strip()):
                        break
                blocks.append("\n".join(block))
                continue
            # GFM 表格：第二行必须是列分隔行，不把普通含 | 的段落当表格。
            if i + 1 < len(section) and "|" in line and re.fullmatch(
                r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*", section[i + 1]
            ):
                header = [line, section[i + 1].strip()]
                rows = []
                i += 2
                while i < len(section) and "|" in section[i] and section[i].strip():
                    rows.append(section[i].strip())
                    i += 1
                group = list(header)
                for row in rows:
                    if len(group) > 2 and len("\n".join(group + [row])) > budget:
                        blocks.append("\n".join(group))
                        group = list(header)
                    group.append(row)
                blocks.append("\n".join(group))
                continue
            paragraph = [line]
            i += 1
            while i < len(section) and section[i].strip():
                next_line = section[i].strip()
                if next_line.startswith(("|", "```", "~~~")) or re.fullmatch(r"-{3,}", next_line):
                    break
                paragraph.append(next_line)
                i += 1
            paragraph = "\n".join(paragraph)
            if len(paragraph) <= budget:
                blocks.append(paragraph)
            else:
                sentences = re.split(r"(?<=[。！？!?；;])", paragraph)
                part = ""
                for sentence in sentences:
                    if part and len(part + sentence) > budget:
                        blocks.append(part)
                        part = ""
                    while len(sentence) > budget:
                        blocks.append(sentence[:budget])
                        sentence = sentence[budget:]
                    part += sentence
                if part:
                    blocks.append(part)

        current = []
        for block in blocks:
            if current and len("\n".join(current + [block])) > budget:
                result.append((prefix + "\n" + "\n".join(current)).strip())
                # 只重叠完整块；不为满足字符 overlap 而切断句子/表格。
                tail = []
                for previous in reversed(current):
                    if len("\n".join([previous] + tail)) > overlap:
                        break
                    tail.insert(0, previous)
                current = tail if len("\n".join(tail + [block])) <= budget else []
            current.append(block)
        if current:
            result.append((prefix + "\n" + "\n".join(current)).strip())
    return result
