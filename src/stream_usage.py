import json
import logging
from typing import Any

from src.interfaces.usage import Usage

logger = logging.getLogger(__name__)


class StreamUsageTracker:
    """Follows the running usage of an OpenAI completions SSE stream as it is forwarded.

    With `continuous_usage_stats`, vLLM puts on each chunk the prompt size and the tokens
    generated so far *for that chunk's choice*, then the request totals on a last chunk with
    empty `choices`. `strip` removes the former, which the OpenAI format does not have.
    """

    def __init__(self, *, strip: bool, choices_per_prompt: int = 1):
        self.failed = False  # the stream carried an error event before its totals
        self._strip = strip
        self._choices_per_prompt = choices_per_prompt
        self._pending = b""
        self._finished = False
        self._prompt_tokens: dict[int, int] = {}  # by prompt index
        self._completion_tokens: dict[int, int] = {}  # by choice index
        self._cached_tokens = 0

    def feed(self, chunk: bytes) -> bytes:
        """Return the complete lines available so far; a partial last line is held back."""
        head, newline, tail = chunk.rpartition(b"\n")
        if not newline:
            self._pending += chunk
            return b""
        lines = (self._pending + head).split(b"\n")
        self._pending = tail
        return b"".join(self._process(line) + b"\n" for line in lines)

    def flush(self) -> bytes:
        rest, self._pending = self._pending, b""
        return self._process(rest)

    def interrupted_usage(self) -> Usage | None:
        """Usage of a stream that stopped before its totals; None if they arrived or nothing did."""
        if self._finished or not self._completion_tokens:
            return None
        return Usage(
            input_tokens=sum(self._prompt_tokens.values()),
            output_tokens=sum(self._completion_tokens.values()),
            cached_tokens=self._cached_tokens,
        )

    def _process(self, line: bytes) -> bytes:
        # Quotes inside generated text are escaped, so these only match real JSON keys.
        if not line.startswith(b"data:") or (b'"usage"' not in line and b'"error"' not in line):
            return line
        # Raising here would cut the client's stream.
        try:
            return self._process_event(line)
        except Exception as e:
            logger.warning("unexpected stream event forwarded as is: %s", type(e).__name__)
            return line

    def _process_event(self, line: bytes) -> bytes:
        event = json.loads(line[len(b"data:") :])
        if event.get("error") and not self._finished:
            self.failed = True
        usage = event.get("usage")
        if not isinstance(usage, dict):
            return line
        choices = event.get("choices")
        # llama.cpp can put its totals, along with `timings`, on the last chunk that has a choice.
        if not choices or "timings" in event:
            self._finished = True
            return line
        self._record(choices[0].get("index") or 0, usage)
        if not self._strip:
            return line
        del event["usage"]
        ending = b"\r" if line.endswith(b"\r") else b""
        return b"data: " + json.dumps(event, separators=(",", ":"), ensure_ascii=False).encode() + ending

    def _record(self, index: int, usage: dict[str, Any]) -> None:
        self._prompt_tokens[index // self._choices_per_prompt] = int(usage.get("prompt_tokens") or 0)
        self._completion_tokens[index] = int(usage.get("completion_tokens") or 0)
        # Only the first chunk carries the cache details.
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            self._cached_tokens = max(self._cached_tokens, int(details.get("cached_tokens") or 0))
