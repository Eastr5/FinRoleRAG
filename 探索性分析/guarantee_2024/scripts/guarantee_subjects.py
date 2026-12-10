"""Optional, question-only extraction of named guaranteed parties."""
import asyncio
import json

from finrolerag.config.llm import get_llm_config
from finrolerag.config.subject_settings import subject_settings
from finrolerag.guarantees import FORMAT, PROMPT, grounded_borrowers
from finrolerag.llm.client import call_llm_with_retry
from finrolerag.tracking.cache import fingerprint, public_model, write_json


def extractor_key(model):
    return fingerprint(public_model(get_llm_config(model)), PROMPT, FORMAT)


async def extract_subjects(questions, model, cache_root):
    folder = cache_root / ("subjects-" + extractor_key(model))
    slots = asyncio.Semaphore(2)

    async def extract(question):
        path = folder / (fingerprint(question) + ".json")
        if path.exists():
            obj = json.loads(path.read_text(encoding="utf-8"))
            if obj["question"] == question:
                return question, grounded_borrowers(question, obj["borrowers"])
        async with slots:
            if not subject_settings().ready:
                raise RuntimeError("Configure and enable a subject endpoint before requesting new predictions")
            raw = await call_llm_with_retry(PROMPT + json.dumps(question, ensure_ascii=False), temperature=0.0,
                                            preferred_model=model, response_format=FORMAT, allow_fallback=False)
        values = json.loads(raw)["borrowers"]
        names = grounded_borrowers(question, values)
        write_json(path, {"question": question, "borrowers": values})
        return question, names

    return dict(await asyncio.gather(*(extract(q) for q in dict.fromkeys(questions))))
