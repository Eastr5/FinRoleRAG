"""Helpers for names taken from Chinese and bilingual guarantee filings."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from finrolerag.guarantees import normalized, usable_alias

__all__ = ["after_unmatched_close", "normalized", "usable_alias", "without_trailing_gloss"]


def after_unmatched_close(text):
    # The extraction window can start inside a previous definition. Keep balanced legal-name qualifiers.
    start = depth = 0
    for i, char in enumerate(text):
        if char in "(（":
            depth += 1
        elif char in ")）":
            if depth:
                depth -= 1
            else:
                start = i + 1
    return text[start:]


def without_trailing_gloss(name):
    # A Chinese short name appended to an English legal name is a gloss. (HONG KONG) in the name is not.
    return re.sub(r"[(（][^()（）]*[\u4e00-\u9fff][^()（）]*[)）]\s*$", "", name).strip()
