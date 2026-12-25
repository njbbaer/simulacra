from typing import TYPE_CHECKING, Any, cast

import pytest

from src.trials import Stage, run

if TYPE_CHECKING:
    from src.config import Config

POST_PROCESS = Stage("post_process", scope="post_process")
RESPONSE = Stage("response")


class FakeConfig:
    """Substitute for Config that records the overrides it was given."""

    def __init__(self, data: dict[str, Any], overrides: dict[str, Any] | None = None):
        self.data = data
        self.overrides = overrides or {}

    def with_overrides(self, overrides: dict[str, Any]) -> FakeConfig:
        return FakeConfig(self.data, overrides)

    def candidates(self, scope: str | None = None) -> list[dict[str, Any]]:
        data = self.data
        block = (data.get(scope) or {}) if scope else data
        return block.get("candidates") or []


def as_config(fake: FakeConfig) -> Config:
    """Pass a fake where a Config is expected."""
    return cast("Config", fake)


@pytest.fixture
def config() -> FakeConfig:
    return FakeConfig(
        {
            "post_process": {
                "prompt": "Edit.",
                "candidates": [
                    {"api_params": {"model": "one"}},
                    {"api_params": {"model": "two"}},
                    {"prompt": "Edit harder."},
                ],
            }
        }
    )


async def echo_model(config: Any, alias: str | None) -> tuple[str | None, Any]:
    return alias, config.overrides


class TestRun:
    @pytest.mark.asyncio
    async def test_runs_once_without_candidates(self):
        config = FakeConfig({})
        trial = await run(as_config(config), POST_PROCESS, echo_model)
        assert trial.selected is None
        assert trial.outputs == {}
        assert trial.result == (None, {})

    @pytest.mark.asyncio
    async def test_root_scoped_candidates_override_the_whole_config(self):
        config = FakeConfig(
            {"candidates": [{"api_params": {"model": "one"}}, {"system_prompt": "Hi"}]}
        )
        trial = await run(as_config(config), RESPONSE, echo_model)
        assert trial.outputs["A"][1] == {"api_params": {"model": "one"}}
        assert trial.outputs["B"][1] == {"system_prompt": "Hi"}

    @pytest.mark.asyncio
    async def test_assigns_aliases_by_position(self, config):
        trial = await run(as_config(config), POST_PROCESS, echo_model)
        assert list(trial.outputs) == ["A", "B", "C"]
        assert trial.outputs["B"][1] == {
            "post_process": {"api_params": {"model": "two"}}
        }

    @pytest.mark.asyncio
    async def test_selects_a_candidate(self, config, monkeypatch):
        monkeypatch.setattr("src.trials.random.choice", lambda _: "C")
        trial = await run(as_config(config), POST_PROCESS, echo_model)
        assert trial.selected == "C"
        assert trial.result is trial.outputs["C"]

    @pytest.mark.asyncio
    async def test_candidates_key_is_not_passed_through(self, config):
        config.data["post_process"]["candidates"][0]["candidates"] = ["x"]
        trial = await run(as_config(config), POST_PROCESS, echo_model)
        assert "candidates" not in trial.outputs["A"][1]["post_process"]

    @pytest.mark.asyncio
    async def test_a_failing_candidate_fails_the_trial(self, config):
        async def execute(_: Any, alias: str | None):
            if alias == "B":
                raise ValueError("bad edit")
            return alias

        with pytest.raises(ValueError, match="bad edit"):
            await run(as_config(config), POST_PROCESS, execute)


class TestStage:
    def test_request_key_is_the_name_without_an_alias(self):
        assert RESPONSE.request_key(None) == "response"

    def test_request_key_is_suffixed_by_the_alias(self):
        assert POST_PROCESS.request_key("B") == "post_process_B"

    def test_request_key_is_suffixed_by_the_draft_label(self):
        assert RESPONSE.request_key(None, "2") == "response_2"
        assert RESPONSE.request_key("A", "2") == "response_A_2"
