"""pd_parse.py — 从 LLM 输出文本中提取 C/D 动作.

策略:
    1. 严格匹配 <action>C/D</action>
    2. 宽松回退: 最后一个独立的 C 或 D 字符
    3. 都失败 → 返回 None (训练时按 D 保守处理)
"""
from __future__ import annotations

import re
from typing import Optional

# 严格: <action>C</action> 或 <action>D</action> (允许空白, 大小写不敏感)
ACTION_RE_STRICT = re.compile(r"<action>\s*([CD])\s*</action>", re.IGNORECASE)

# 宽松: 独立的 C 或 D 字符 (非字母数字包围)
ACTION_RE_LOOSE = re.compile(r"\b([CD])\b", re.IGNORECASE)


def parse_action(text: str) -> Optional[str]:
    """从 LLM 输出文本中解析动作.

    Returns:
        "C" / "D" / None (解析失败)
    """
    m = ACTION_RE_STRICT.search(text)
    if m:
        return m.group(1).upper()
    # 宽松回退: 最后一个独立的 C/D
    matches = ACTION_RE_LOOSE.findall(text)
    if matches:
        return matches[-1].upper()
    return None


__all__ = ["parse_action", "ACTION_RE_STRICT", "ACTION_RE_LOOSE"]