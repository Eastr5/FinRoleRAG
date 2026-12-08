"""Monetary amounts as (currency, base units), shared by extraction checks and answer scoring."""
import re
import unicodedata
from decimal import Decimal

CURRENCIES = {"人民币": "CNY", "元人民币": "CNY", "元": "CNY", "圆": "CNY", "RMB": "CNY", "CNY": "CNY",
              "美元": "USD", "美金": "USD", "USD": "USD", "欧元": "EUR", "EUR": "EUR", "日元": "JPY",
              "港元": "HKD", "港币": "HKD", "英镑": "GBP", "澳元": "AUD", "新加坡元": "SGD",
              "瑞士法郎": "CHF", "韩元": "KRW", "泰铢": "THB", "加元": "CAD", "日圆": "JPY"}
CURRENCY = "|".join(sorted(CURRENCIES, key=len, reverse=True))
DIGITS = {c: i for seq in ("零一二三四五六七八九", "〇壹贰叁肆伍陆柒捌玖") for i, c in enumerate(seq)} | {"两": 2}
UNITS = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000}
CN = "".join(DIGITS) + "".join(UNITS) + "万亿"
MONEY = re.compile(
    rf"(?P<prefix>{CURRENCY})?\s*(?:(?P<number>(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?)"
    rf"\s*(?P<scale>亿|万)?|(?P<chinese>[{CN}]+))\s*(?P<suffix>{CURRENCY})?", re.I
)
MISSING = {"", "-", "—", "无", "未说明", "未披露", "未提及", "不详", "未知"}


def chinese_number(s):
    total = section = group = digit = 0
    for ch in s:
        if ch in DIGITS:
            digit = DIGITS[ch]
        elif ch in UNITS:
            group += (digit or 1) * UNITS[ch]
            digit = 0
        elif ch == "万":
            section = (section + group + digit) * 10_000
            group = digit = 0
        else:
            total = (total + section + group + digit) * 100_000_000
            section = group = digit = 0
    return Decimal(total + section + group + digit)


def normalize_money_units(text):
    text = unicodedata.normalize("NFKC", str(text))
    return re.sub(rf"(?<=\d)\s*\(\s*((?:万|亿)?(?:{CURRENCY}))\s*\)", r"\1", text)


def money_mentions(text):
    """Yield monetary expressions in order. Dates, section numbers and unquantified fields have no value."""
    text = normalize_money_units(text)
    for match in MONEY.finditer(text):
        prefix, suffix = (CURRENCIES.get((match[k] or "").upper()) for k in ("prefix", "suffix"))
        if not (prefix or suffix or match["scale"]):
            continue
        if prefix and suffix and prefix != suffix and suffix != "CNY":
            continue
        if match["scale"] and not (prefix or suffix) and re.match(r"[股人件套台吨笔]", text[match.end():]):
            continue
        if match["number"]:
            value = Decimal(match["number"].replace(",", "")) * {"亿": 10**8, "万": 10**4, None: 1}[match["scale"]]
        else:
            if match["chinese"] in ("万", "亿"):
                continue
            value = chinese_number(match["chinese"])
        yield prefix or suffix or "CNY", value


def same_amount(left, right):
    a, b = set(money_mentions(left)), set(money_mentions(right))
    if a or b:
        return bool(a) and a == b
    return str(left).strip() in MISSING and str(right).strip() in MISSING
