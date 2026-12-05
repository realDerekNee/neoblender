"""Prompt construction, code extraction and token estimates."""

import os
import re

from . import execute

PROMPTS = os.path.join(execute.EVAL_DIR, "prompts")
SKILL_MD = os.path.join(execute.ROOT, "SKILL.md")

TRACK_LINE = {
    "hb": "Write the HyperBlend DSL script.",
    "bpy": "Write the Blender Python (bpy) script.",
}
FENCE_LANG = {"hb": ("hb", "hyperblend"), "bpy": ("python", "py")}


def _read(name):
    return open(os.path.join(PROMPTS, name)).read()


def system_prompt(track, bpy_variant="bpy"):
    if track == "hb":
        return _read("system_hb.md").replace("{{SKILL_MD}}", open(SKILL_MD).read().strip())
    return _read("system_bpy.md" if bpy_variant == "bpy" else "system_bpy_bare.md")


def user_prompt(task, track):
    return _read("user.md").replace("{{TASK_PROMPT}}", task["prompt"]).replace("{{TRACK_LINE}}", TRACK_LINE[track]).strip()


def repair_prompt(error):
    err = (error or "").strip()
    if len(err) > 1500:
        err = "..." + err[-1500:]
    return _read("repair.md").replace("{{ERROR}}", err).strip()


_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[^\n]*\n(.*?)(?:```|\Z)", re.S)


def extract_code(text, track):
    """-> (code, contract_ok). First fenced block (preferring the track's language tag); falls back to the
    whole reply when there is no fence (recorded as a contract violation)."""
    blocks = _FENCE.findall(text or "")
    if not blocks:
        return (text or "").strip(), False
    want = FENCE_LANG[track]
    tagged = [b for lang, b in blocks if lang.lower() in want]
    code = (tagged or [b for _, b in blocks])[0]
    contract_ok = len(blocks) == 1 and bool(tagged)
    return code.strip() + "\n", contract_ok


_ENC = None


def count_tokens(text):
    global _ENC
    if _ENC is None:
        import tiktoken

        _ENC = tiktoken.get_encoding(execute.CONFIG.get("tokenizer", "o200k_base"))
    return len(_ENC.encode(text or ""))


def strip_comments(code, track):
    mark = "#"
    return "\n".join(l for l in code.splitlines() if not l.lstrip().startswith(mark) and l.strip())
