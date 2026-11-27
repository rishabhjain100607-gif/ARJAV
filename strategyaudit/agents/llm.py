"""
Optional Claude (Anthropic API) access, shared by the Generator and the Judge.

* Reads ANTHROPIC_API_KEY from the environment. If it is missing, or the
  `anthropic` package is not installed, everything falls back to deterministic
  modes and the run says so.
* A hard cap (config.LLM_MAX_CALLS) limits cost.
* The model only ever returns TEXT. Strategy specs are parsed as JSON and
  validated against the schema; nothing the model writes is ever executed.
"""
from __future__ import annotations

import config


class LLM:
    def __init__(self, enabled: bool = True, log=print):
        self.log = log
        self.calls = 0
        self.max_calls = config.LLM_MAX_CALLS
        self.client = None
        self.status = "off"
        self.errors = []
        if not enabled:
            self.status = "disabled by --no-llm"
            return
        if not config.ANTHROPIC_API_KEY:
            self.status = "no ANTHROPIC_API_KEY set - deterministic mode"
            return
        try:
            import anthropic
            self._anthropic = anthropic
            self.client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY, max_retries=2, timeout=180)
            self.status = f"on ({config.LLM_MODEL}, max {self.max_calls} calls)"
        except Exception as exc:
            self.status = f"anthropic package unavailable ({exc}) - deterministic mode"

    @property
    def available(self) -> bool:
        return self.client is not None and self.calls < self.max_calls

    def ask(self, system: str, prompt: str, max_tokens: int = 4000) -> str | None:
        """One call. Returns the text, or None on any failure (never raises)."""
        if not self.available:
            return None
        self.calls += 1
        a = self._anthropic
        kwargs = dict(model=config.LLM_MODEL, max_tokens=max_tokens, system=system,
                      output_config={"effort": "low"},
                      messages=[{"role": "user", "content": prompt}])
        try:
            try:
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            except (a.BadRequestError, TypeError):
                # older SDK / account without the fallback beta: plain request
                resp = self.client.messages.create(**kwargs)
            if getattr(resp, "stop_reason", None) == "refusal":
                self.errors.append("model declined the request")
                return None
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            return text.strip() or None
        except a.AuthenticationError:
            self.errors.append("API key was rejected - check ANTHROPIC_API_KEY")
            self.client = None
        except a.RateLimitError:
            self.errors.append("rate limited by the API")
        except a.APIConnectionError:
            self.errors.append("could not reach the Anthropic API (internet?)")
        except a.APIStatusError as exc:
            self.errors.append(f"API error {exc.status_code}")
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}")
        return None
