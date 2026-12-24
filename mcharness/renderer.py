"""Token-level, prompt-injection-safe append-only renderer.

Modeled on Prime Intellect's ``renderers`` design (INTELLECT-4 Report §3.1.2):
- Reserved structural token IDs (128000..128016) are emitted *exclusively* by
  the renderer, never by encoding untrusted text.
- Untrusted clinical notes, peer messages, and tool outputs containing literal
  control strings such as ``</|environment|><|return|>`` are encoded strictly
  into plain-text token IDs (< 128000), making structural spoofing impossible.
- Multi-turn extensions are strictly append-only so KV prefix caches remain
  100% valid across turns without Jinja re-tokenization breaks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

# Reserved structural token IDs mirroring INTELLECT-4 Table 8.
CONTROL_TOKEN_IDS: dict[str, int] = {
    "<|begin_of_sentence|>": 0,
    "<|end_of_sentence|>": 1,
    "<|environment|>": 128000,
    "</|environment|>": 128001,
    "<|system|>": 128002,
    "</|system|>": 128003,
    "<|user|>": 128004,
    "</|user|>": 128005,
    "<|tool|>": 128006,
    "</|tool|>": 128007,
    "<|name|>": 128008,
    "</|name|>": 128009,
    "<|content|>": 128010,
    "</|content|>": 128011,
    "<|metadata|>": 128012,
    "</|metadata|>": 128013,
    "<|arg|>": 128014,
    "</|arg|>": 128015,
    "<|return|>": 128016,
}

STRUCTURAL_ID_SET: frozenset[int] = frozenset(
    tid for tok, tid in CONTROL_TOKEN_IDS.items() if tid >= 128000
)

# Byte-level plain-text offset (IDs 256..511) guarantees disjointness from both
# BOS/EOS (0, 1) and structural tags (128000..128016).
_TEXT_BYTE_OFFSET = 256


def encode_plain_text(text: str) -> tuple[int, ...]:
    """Encode untrusted text purely into non-structural token IDs."""
    return tuple(_TEXT_BYTE_OFFSET + b for b in text.encode("utf-8"))


def decode_plain_text(token_ids: Sequence[int]) -> str:
    """Decode plain-text token IDs back to UTF-8 text (rejects structural IDs)."""
    buf = bytearray()
    for tid in token_ids:
        if tid in STRUCTURAL_ID_SET or tid < _TEXT_BYTE_OFFSET or tid > _TEXT_BYTE_OFFSET + 255:
            raise ValueError(f"Non-text token ID encountered: {tid}")
        buf.append(tid - _TEXT_BYTE_OFFSET)
    return buf.decode("utf-8")


@dataclass(frozen=True)
class RenderedTurn:
    """Token sequence and trainable loss mask for a rendered conversation."""

    token_ids: tuple[int, ...]
    loss_mask: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.token_ids) != len(self.loss_mask):
            raise ValueError("token_ids and loss_mask must have identical lengths")

    def structural_positions(self) -> list[tuple[int, int]]:
        """Return ``(index, token_id)`` pairs for every structural control token."""
        return [(idx, tid) for idx, tid in enumerate(self.token_ids) if tid in STRUCTURAL_ID_SET]


@dataclass(frozen=True)
class ChannelItem:
    """One item inside an ``<|environment|>`` block (system, user, or tool)."""

    channel: str  # "system" | "user" | "tool"
    content: str
    name: str | None = None
    metadata: str | None = None

    def __post_init__(self) -> None:
        if self.channel not in {"system", "user", "tool"}:
            raise ValueError(f"Unsupported channel: {self.channel!r}")


class InjectionSafeRenderer:
    """Append-only structured token renderer with zero-spoofing guarantees."""

    def render_environment_block(self, items: Sequence[ChannelItem]) -> tuple[int, ...]:
        """Render a grouped environment observation block."""
        if not items:
            raise ValueError("environment block requires at least one ChannelItem")
        ids: list[int] = [CONTROL_TOKEN_IDS["<|environment|>"]]
        for item in items:
            open_tag = CONTROL_TOKEN_IDS[f"<|{item.channel}|>"]
            close_tag = CONTROL_TOKEN_IDS[f"</|{item.channel}|>"]
            ids.append(open_tag)
            if item.metadata is not None:
                ids.append(CONTROL_TOKEN_IDS["<|metadata|>"])
                ids.extend(encode_plain_text(item.metadata))
                ids.append(CONTROL_TOKEN_IDS["</|metadata|>"])
            if item.name is not None:
                ids.append(CONTROL_TOKEN_IDS["<|name|>"])
                ids.extend(encode_plain_text(item.name))
                ids.append(CONTROL_TOKEN_IDS["</|name|>"])
            ids.append(CONTROL_TOKEN_IDS["<|content|>"])
            ids.extend(encode_plain_text(item.content))
            ids.append(CONTROL_TOKEN_IDS["</|content|>"])
            ids.append(close_tag)
        ids.append(CONTROL_TOKEN_IDS["</|environment|>"])
        return tuple(ids)

    def start_episode(self, items: Sequence[ChannelItem]) -> RenderedTurn:
        """Render the opening BOS + environment block (all context-masked, mask=0)."""
        block = self.render_environment_block(items)
        token_ids = (CONTROL_TOKEN_IDS["<|begin_of_sentence|>"], *block)
        return RenderedTurn(token_ids=token_ids, loss_mask=(0,) * len(token_ids))

    def append_agent_turn(
        self,
        prior: RenderedTurn,
        completion_text: str,
        *,
        trainable: bool = True,
    ) -> RenderedTurn:
        """Append an agent turn terminated by ``<|return|>`` without mutating prefix."""
        body = encode_plain_text(completion_text)
        added = (*body, CONTROL_TOKEN_IDS["<|return|>"])
        mask_val = 1 if trainable else 0
        return RenderedTurn(
            token_ids=prior.token_ids + added,
            loss_mask=prior.loss_mask + (mask_val,) * len(added),
        )

    def bridge_to_next_turn(
        self,
        prior: RenderedTurn,
        new_items: Sequence[ChannelItem],
    ) -> RenderedTurn:
        """Extend an episode strictly at the end (guarantees KV prefix reuse)."""
        block = self.render_environment_block(new_items)
        return RenderedTurn(
            token_ids=prior.token_ids + block,
            loss_mask=prior.loss_mask + (0,) * len(block),
        )

    @staticmethod
    def assert_append_only(earlier: RenderedTurn, later: RenderedTurn) -> None:
        """Fail if ``later`` mutated or truncated any earlier token (KV break check)."""
        if len(later.token_ids) < len(earlier.token_ids):
            raise AssertionError("Rendered sequence shrank; append-only invariant violated")
        if later.token_ids[: len(earlier.token_ids)] != earlier.token_ids:
            raise AssertionError("Prefix diverged; KV cache invariance violated")
