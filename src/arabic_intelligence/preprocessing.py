"""Arabic text normalization utilities.

The default normalization is intentionally conservative: it normalizes common
orthographic variants but does not remove negation words or sentiment-bearing
emoji. Keep the raw text in the dataset and normalize only inside the model
pipeline so preprocessing can be reproduced.
"""

from __future__ import annotations

import html
import re
import unicodedata

_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL_RE = re.compile(r"\u0640")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@\w+")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_TEXT_RE = re.compile(r"[^\w\s\u0600-\u06FF]", flags=re.UNICODE)


def normalize_arabic(
    text: object,
    *,
    remove_diacritics: bool = True,
    normalize_alef: bool = True,
    normalize_yaa: bool = True,
    normalize_taa_marbuta: bool = False,
    remove_urls: bool = True,
    remove_mentions: bool = True,
    keep_emoji: bool = True,
) -> str:
    """Normalize Arabic text while preserving negation and (by default) emoji.

    Args:
        text: Any value; null-like values become an empty string.
        remove_diacritics: Remove Arabic tashkeel and Quranic annotation marks.
        normalize_alef: Map أ/إ/آ to ا.
        normalize_yaa: Map ى to ي.
        normalize_taa_marbuta: Optionally map ة to ه; disabled by default.
        remove_urls: Remove URL strings.
        remove_mentions: Remove social-media @mentions.
        keep_emoji: Preserve emoji and other non-Arabic symbols if True.

    Returns:
        A whitespace-normalized string.
    """
    if text is None:
        return ""
    value = html.unescape(str(text))
    value = unicodedata.normalize("NFKC", value)

    if remove_urls:
        value = _URL_RE.sub(" ", value)
    if remove_mentions:
        value = _MENTION_RE.sub(" ", value)
    value = _TATWEEL_RE.sub("", value)

    if remove_diacritics:
        value = _DIACRITICS_RE.sub("", value)
    if normalize_alef:
        value = re.sub(r"[أإآٱ]", "ا", value)
    if normalize_yaa:
        value = value.replace("ى", "ي")
    if normalize_taa_marbuta:
        value = value.replace("ة", "ه")

    # Keep hashtag content but remove the marker.
    value = value.replace("#", " ")

    if not keep_emoji:
        value = _NON_TEXT_RE.sub(" ", value)

    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value


def tokenize_arabic(text: object) -> list[str]:
    """A lightweight whitespace tokenizer for baseline experiments."""
    normalized = normalize_arabic(text)
    return normalized.split() if normalized else []
