"""한국어 조사를 앞말 받침에 맞춰 하나로 고른다("루미 R1은(는)" 대신 "루미 R1은").

앞말 끝의 괄호 설명은 건너뛰고 괄호 앞 낱말에 맞춘다(예: "공간 패턴(움직이는 무늬)은").
숫자는 읽는 소리로(1.0 → 영, 1.1 → 일), 영문자는 이름으로 읽는 소리로(L 엘, M 엠, N 엔, R 알) 판단한다.
웹플레이어와 설명 서버가 함께 쓰며 표준 라이브러리에만 의존한다.
"""

from __future__ import annotations

import re

PAIRS = {"은/는": ("은", "는"), "이/가": ("이", "가"), "을/를": ("을", "를"), "과/와": ("과", "와"),
         "으로/로": ("으로", "로"), "이에요/예요": ("이에요", "예요")}
# 숫자·영문자 끝소리: 받침 없음 None, 받침 "ㄹ", 그 밖의 받침 "x"
_DIGITS = {"0": "x", "1": "ㄹ", "2": None, "3": "x", "4": None, "5": None, "6": "x", "7": "ㄹ", "8": "ㄹ", "9": None}
_LETTERS = {"l": "ㄹ", "r": "ㄹ", "m": "x", "n": "x"}
_TRAILING = re.compile(r"\s*(?:\([^()]*\)|\[[^\[\]]*\])\s*$")


def final_sound(word: str) -> str | None:
    """앞말의 끝소리: 받침 없음 None, ㄹ 받침 "ㄹ", 그 밖의 받침 "x"."""
    text = word.strip()
    while True:   # 끝의 괄호 설명은 건너뛴다
        trimmed = _TRAILING.sub("", text)
        if trimmed == text or not trimmed:
            break
        text = trimmed
    text = text.rstrip(" .,·'\"”’)")
    if not text:
        return None
    char = text[-1]
    if "가" <= char <= "힣":
        final = (ord(char) - 0xAC00) % 28
        return None if final == 0 else "ㄹ" if final == 8 else "x"
    if char.isdigit():
        return _DIGITS.get(char)
    return _LETTERS.get(char.lower())


def josa(word: str, pair: str) -> str:
    """앞말 + 받침에 맞는 조사(pair는 "은/는", "이/가", "을/를", "과/와", "으로/로", "이에요/예요")."""
    with_final, without = PAIRS[pair]
    sound = final_sound(word)
    if pair == "으로/로":
        return word + ("으로" if sound == "x" else "로")
    return word + (with_final if sound else without)
