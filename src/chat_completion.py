from typing import Any


class ChatCompletion:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        if self._error_message:
            raise RuntimeError(self._error_message)

    @property
    def content(self) -> str:
        return (self._choice["message"]["content"] or "").strip()

    @property
    def id(self) -> str | None:
        return self.response.get("id")

    @property
    def provider(self) -> str | None:
        return self.response.get("provider")

    @property
    def prompt_tokens(self) -> int:
        return self._usage["prompt_tokens"]

    @property
    def completion_tokens(self) -> int:
        return self._usage["completion_tokens"]

    @property
    def cached_tokens(self) -> int:
        return self._usage["prompt_tokens_details"]["cached_tokens"]

    @property
    def reasoning_tokens(self) -> int:
        details = self._usage.get("completion_tokens_details") or {}
        return details.get("reasoning_tokens") or 0

    @property
    def cost(self) -> float:
        """Return the cost, or the upstream cost when billed to your own key."""
        details = self._usage.get("cost_details") or {}
        return self._usage["cost"] or details.get("upstream_inference_cost", 0.0)

    @property
    def plan_cost(self) -> float:
        """Return the API-price value of usage covered by a subscription plan."""
        return self._usage.get("plan_cost", 0.0)

    @property
    def plan_usage(self) -> dict[str, dict[str, Any]] | None:
        """Return the utilization and reset time of each subscription limit window."""
        return self._usage.get("plan_usage")

    def request_fields(self) -> dict[str, Any]:
        """Return the fields of the request's telemetry row."""
        return {
            "generation_id": self.id,
            "provider": self.provider,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cost": self.cost,
            "plan_cost": self.plan_cost,
            "plan_usage": self.plan_usage,
            "chars": len(self.content),
        }

    def validate(self) -> None:
        """Raise if the response was cut off or empty."""
        if self._finish_reason == "length":
            raise RuntimeError("Response exceeded maximum length")
        if not self.content:
            if self._finish_reason and self._finish_reason != "stop":
                raise RuntimeError(
                    f"Response was empty (finish reason: {self._finish_reason})"
                )
            raise RuntimeError("Response was empty")

    @property
    def _usage(self) -> dict[str, Any]:
        return self.response["usage"]

    @property
    def _choice(self) -> dict[str, Any]:
        return self.response["choices"][0]

    @property
    def _finish_reason(self) -> str | None:
        return self._choice.get("finish_reason")

    @property
    def _error_message(self) -> str:
        return self.response.get("error", {}).get("message", "")
