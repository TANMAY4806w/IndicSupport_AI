"""Public dataset seed loader and Hinglish adapter using Hugging Face Bitext."""

from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd

BITEXT_DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

CATEGORY_TO_INTENT: dict[str, str] = {
    "PAYMENT": "billing",
    "INVOICE": "billing",
    "REFUND": "billing",
    "SUBSCRIPTION": "billing",
    "ACCOUNT": "technical",
    "FEEDBACK": "complaint",
    "CANCEL": "complaint",
    "DELIVERY": "complaint",
    "CONTACT": "general",
    "SHIPPING": "general",
    "ORDER": "general",
}

HINGLISH_WRAPPERS: dict[str, tuple[list[str], list[str]]] = {
    "high": (
        ["Bhai urgent hai,", "Please turant dekho:", "Abhi tak nahi hua —", "ASAP help chahiye:"],
        ["jaldi solve karo please!", "aaj hi fix chahiye.", "bahut problem ho rahi hai."],
    ),
    "medium": (
        ["Hi team,", "Hello support,", "Sir/Madam,", "Ek query hai:"],
        ["please check karke bataye.", "kab tak hoga update?", "thoda jaldi dekh lijiye."],
    ),
    "low": (
        ["Hi,", "Namaste,", "Just puchna tha —", "Jab time mile tab batana,"],
        ["koi jaldi nahi hai.", "bas info chahiye thi.", "thanks in advance."],
    ),
}

PLACEHOLDER_VALUES: dict[str, tuple[str, ...]] = {
    "order number": ("#ORD-4821", "#IND-9034", "#TXN-7712"),
    "refund amount": ("₹499", "₹1,299", "₹2,499"),
    "money amount": ("₹499", "₹1,299", "₹2,499"),
    "payment method": ("UPI", "PhonePe", "GPay", "credit card"),
    "account type": ("Premium", "Pro", "Standard"),
    "person name": ("Rahul", "Priya", "Amit"),
    "delivery city": ("Pune", "Mumbai", "Delhi", "Bengaluru"),
}


def _replace_placeholders(text: str, rng: random.Random) -> str:
    def _sub(match: re.Match[str]) -> str:
        key = match.group(1).strip().lower()
        for k, vals in PLACEHOLDER_VALUES.items():
            if k in key:
                return rng.choice(vals)
        return "#REF-3309"

    return re.sub(r"\{\{([^}]+)\}\}", _sub, text)


def _derive_urgency(text: str, intent: str, rng: random.Random) -> str:
    lower = text.lower()
    if any(w in lower for w in ("urgent", "asap", "immediately", "complaint", "problem", "error", "cancel")):
        return rng.choices(["high", "medium", "low"], weights=[0.50, 0.40, 0.10], k=1)[0]
    if intent in ("billing", "complaint"):
        return rng.choices(["high", "medium", "low"], weights=[0.40, 0.45, 0.15], k=1)[0]
    if intent == "technical":
        return rng.choices(["high", "medium", "low"], weights=[0.35, 0.45, 0.20], k=1)[0]
    return rng.choices(["high", "medium", "low"], weights=[0.10, 0.35, 0.55], k=1)[0]


def load_bitext_hinglish_seed(
    raw_dir: Path,
    sample_size: int = 600,
    seed: int = 42,
) -> pd.DataFrame:
    """Load/cache Bitext public support queries and adapt them into code-mixed Hinglish."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / "bitext_seed.csv"

    if cache_path.exists():
        raw_df = pd.read_csv(cache_path)
    else:
        import datasets

        ds = datasets.load_dataset(BITEXT_DATASET_ID, split="train")
        raw_df = ds.to_pandas()[["instruction", "category", "intent"]].rename(
            columns={"intent": "bitext_intent"}
        )
        raw_df.to_csv(cache_path, index=False, encoding="utf-8")

    rng = random.Random(seed)
    raw_df = raw_df[raw_df["category"].isin(CATEGORY_TO_INTENT)].copy()
    raw_df["mapped_intent"] = raw_df["category"].map(CATEGORY_TO_INTENT)

    per_intent = max(1, sample_size // 4)
    sampled_parts = []
    for intent_name, grp in raw_df.groupby("mapped_intent"):
        n = min(len(grp), per_intent)
        sampled_parts.append(grp.sample(n=n, random_state=seed))
    sampled = pd.concat(sampled_parts, ignore_index=True).sample(frac=1.0, random_state=seed)

    records: list[dict[str, str | int]] = []
    seen: set[str] = set()
    for _, row in sampled.iterrows():
        if len(records) >= sample_size:
            break
        base_text = _replace_placeholders(str(row["instruction"]).strip(), rng)
        mapped_intent = str(row["mapped_intent"])
        urgency = _derive_urgency(base_text, mapped_intent, rng)

        prefixes, suffixes = HINGLISH_WRAPPERS[urgency]
        roll = rng.random()
        if roll < 0.45:
            text = f"{rng.choice(prefixes)} {base_text} — {rng.choice(suffixes)}"
        elif roll < 0.80:
            text = f"{rng.choice(prefixes)} {base_text}"
        else:
            text = f"{base_text} ({rng.choice(suffixes)})"

        text = " ".join(text.split())
        if text in seen:
            continue
        seen.add(text)
        records.append(
            {
                "text": text,
                "language": "hinglish",
                "intent": mapped_intent,
                "urgency": urgency,
                "source": "bitext_hinglish_adapted",
                "char_len": len(text),
            }
        )

    return pd.DataFrame(records)
