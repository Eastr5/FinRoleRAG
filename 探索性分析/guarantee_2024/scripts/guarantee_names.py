"""Helpers for names taken from Chinese and bilingual guarantee filings."""
import re
import unicodedata


def normalized(name):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(name))).casefold()


def usable_alias(name):
    stripped = re.sub(r"[\s.,]", "", normalized(name))
    return stripped not in {"", "*", "co", "ltd", "limited", "coltd", "colimited", "llc", "inc", "spa",
                            "有限公司", "股份有限公司", "有限责任公司"}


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
