"""utils.py — 项目级工具模块.

包含:
    - trl_compat:  TRL 0.21 + transformers 5.x 兼容性 monkey patch
                  (修复 is_*_available() 返回 tuple 与 PreTrainedModel.warnings_issued 缺失)
    - chat_format: 统一 chat message 列表 → 文本
"""
from __future__ import annotations


def patch_trl_compat() -> None:
    """必须先于 `from trl import ...` 调用.

    TRL 0.21 的某些内部代码检查 transformers 子模块版本,
    但 transformers 5.x 的 `is_*_available()` 返回 `(bool, version_str)` 元组,
    TRL 期望返回 bool. 该函数将所有此类检查强制返回 bool.
    """
    import trl.import_utils as tiu

    for name in dir(tiu):
        if not (name.startswith("is_") and name.endswith("_available")):
            continue
        fn = getattr(tiu, name)
        if not callable(fn):
            continue
        try:
            val = fn()
        except Exception:
            continue
        if isinstance(val, tuple):
            real = bool(val[0])
            setattr(tiu, name, lambda *a, _r=real, **k: _r)

    # transformers.PreTrainedModel.warnings_issued 在 transformers 5.x 中被移除,
    # 但 TRL 0.21 仍然引用, 需要手动添加
    from transformers import PreTrainedModel
    if not hasattr(PreTrainedModel, "warnings_issued"):
        PreTrainedModel.warnings_issued = {}


def chat_messages_to_text(tokenizer, messages: list[dict], add_generation_prompt: bool = True) -> str:
    """统一接口: chat messages list → tokenized 文本.

    Args:
        tokenizer: HuggingFace tokenizer
        messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]
        add_generation_prompt: 是否在末尾添加 assistant 的起始标记

    Returns:
        tokenizer.apply_chat_template(...) 后的字符串
    """
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )


__all__ = ["patch_trl_compat", "chat_messages_to_text"]