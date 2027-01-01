"""Strict Unicode 12.1+ Charset loader and token codec for Mongolia-OCR."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import yaml

from .constants import ALL_MONGOLIAN_CONTROL_CHARS

DEFAULT_CHARSET_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "charset_mongolian.yaml"
)


class MongolianCharset:
    """Deterministic character vocabulary supporting both Attention Decoder and CTC Head."""

    def __init__(self, special_tokens: Sequence[str], characters: Sequence[str]) -> None:
        self.special_tokens = list(special_tokens)
        self.characters = list(characters)
        self.tokens: list[str] = self.special_tokens + self.characters

        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Duplicate tokens detected in MongolianCharset.")

        self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.tokens)}
        self.id_to_token: dict[int, str] = {idx: tok for idx, tok in enumerate(self.tokens)}

        self.pad_id = self.token_to_id["<pad>"]
        self.bos_id = self.token_to_id["<bos>"]
        self.eos_id = self.token_to_id["<eos>"]
        self.unk_id = self.token_to_id["<unk>"]
        self.blank_id = self.token_to_id["<blank>"]

        self._special_ids = frozenset(
            {self.pad_id, self.bos_id, self.eos_id, self.unk_id, self.blank_id}
        )
        self.charset_set = frozenset(self.characters)

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CHARSET_PATH) -> MongolianCharset:
        """Load charset specification from YAML config."""
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        special_tokens: list[str] = cfg["special_tokens"]
        characters: list[str] = []
        seen: set[str] = set()
        for group_name, hex_codes in cfg["groups"].items():
            for code_hex in hex_codes:
                ch = chr(int(code_hex, 16))
                if ch in seen:
                    raise ValueError(
                        f"Duplicate codepoint U+{code_hex} in charset group '{group_name}'."
                    )
                seen.add(ch)
                characters.append(ch)
        return cls(special_tokens=special_tokens, characters=characters)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        strict: bool = False,
    ) -> list[int]:
        """Encode a Unicode string to token IDs."""
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in text:
            tid = self.token_to_id.get(ch)
            if tid is None:
                if strict:
                    raise ValueError(
                        f"Character {ch!r} (U+{ord(ch):04X}) is outside the v1.0 charset."
                    )
                tid = self.unk_id
            ids.append(tid)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], stop_at_eos: bool = True) -> str:
        """Decode Attention Decoder token IDs back into a Unicode string."""
        chars: list[str] = []
        for idx in ids:
            if stop_at_eos and idx == self.eos_id:
                break
            if idx in self._special_ids:
                continue
            chars.append(self.id_to_token[idx])
        return "".join(chars)

    def ctc_decode(self, ids: Iterable[int]) -> str:
        """Greedy CTC collapse (remove consecutive duplicates and CTC blank tokens)."""
        chars: list[str] = []
        prev: int | None = None
        for idx in ids:
            if idx != prev and idx != self.blank_id and idx not in self._special_ids:
                chars.append(self.id_to_token[idx])
            prev = idx
        return "".join(chars)

    def unsupported_chars(self, text: str) -> set[str]:
        """Return characters in text not covered by this charset."""
        return {ch for ch in text if ch not in self.charset_set}

    @staticmethod
    def is_control_char(ch: str) -> bool:
        return ch in ALL_MONGOLIAN_CONTROL_CHARS
