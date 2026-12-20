"""Vietnamese syllable tokenization and approximate orthographic prosody."""
from __future__ import annotations
import re
import unicodedata as ud

TONES = {"\u0300": "huyen", "\u0301": "sac", "\u0309": "hoi", "\u0303": "nga", "\u0323": "nang"}
VOWELS = frozenset("aăâeêioôơuưy")
BANG = frozenset(("ngang", "huyen"))

def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", ud.normalize("NFC", text.casefold()), flags=re.UNICODE)

def tone(word: str) -> str:
    return next((TONES[c] for c in ud.normalize("NFD", word) if c in TONES), "ngang")

def rhyme(word: str) -> str:
    """Strip only tone marks, not vowel diacritics; approximate exact written rhyme."""
    w = ud.normalize("NFC", "".join(c for c in ud.normalize("NFD", word.casefold()) if c not in TONES))
    if w.startswith("qu") and len(w) > 2:
        rest = w[2:]
        w = ("o" if rest[0] in "aăe" else "u") + rest
    elif w.startswith("gi") and len(w) > 2 and w[2] in VOWELS:
        w = w[2:]
    result = next((w[i:] for i, c in enumerate(w) if c in VOWELS), "")
    return "i" if result == "y" else result

def is_syllable(w: str) -> bool:
    # A conservative alphabet/visible vowel check, not a full Vietnamese lexicon.
    plain = ud.normalize("NFD", w)
    return bool(rhyme(w)) and all(c in "abcdefghijklmnopqrstuvwxyzđ" or ud.category(c) == "Mn" for c in plain)

def required_tone(pos: int):
    return "trac" if pos == 4 else "bang" if pos in (2, 6, 8) else None

def tone_ok(word: str, position: int) -> bool:
    t = required_tone(position)
    return t is None or ((tone(word) in BANG) == (t == "bang"))

def form_metrics(lines: list[list[str]], n_lines: int = 4):
    """Fixed denominators ensure missing lines/failures never inflate compliance."""
    def get(i, j):
        return lines[i][j - 1] if i < len(lines) and j <= len(lines[i]) else None
    lengths = [i < len(lines) and len(lines[i]) == 6 + 2 * (i % 2) for i in range(n_lines)]
    tones = []
    contrasts = []
    rhymes = []
    for i in range(n_lines):
        for j in (2, 4, 6, 8) if i % 2 else (2, 4, 6):
            w = get(i, j)
            tones.append(bool(w and is_syllable(w) and tone_ok(w, j)))
        if i % 2:
            a, b = get(i, 6), get(i, 8)
            contrasts.append(bool(a and b and tone(a) in BANG and tone(b) in BANG and tone(a) != tone(b)))
        if i:
            a, b = get(i - 1, 6 if i % 2 else 8), get(i, 6)
            rhymes.append(bool(a and b and rhyme(a) and rhyme(a) == rhyme(b)))
    checks = {"length": lengths, "tone": tones, "rhyme": rhymes, "contrast": contrasts}
    result = {key: {"passed": sum(vals), "total": len(vals)} for key, vals in checks.items()}
    result["strict"] = {"passed": int(len(lines) == n_lines and all(all(v) for v in checks.values())), "total": 1}
    return result
