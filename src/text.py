"""Text normalisation shared by training and inference (standard library only)."""
import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_USER = re.compile(r"@\w+")
_REPEAT = re.compile(r"(.)\1{2,}")  # soooo -> soo
_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalise noisy social-media text without destroying Hinglish spelling variants."""
    text = str(text).lower()
    text = _URL.sub(" <url> ", text)
    text = _USER.sub(" <user> ", text)
    text = _REPEAT.sub(r"\1\1", text)
    return _SPACE.sub(" ", text).strip()
