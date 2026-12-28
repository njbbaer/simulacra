import asyncio
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from . import llm, trials
from .chat_completion import ChatCompletion
from .config import Config
from .message import Message
from .request_recorder import RequestRecorder
from .response_transform import (
    ResponseFormatError,
    extract_tag,
    strip_tags,
    transform_response,
)
from .telemetry import Telemetry
from .turn_stats import TurnStats

RESPONSE = trials.Stage("response")
POST_PROCESS = trials.Stage("post_process", scope="post_process")

CACHE_TTL_SECONDS = 15 * 60
CACHE_WRITE_SECONDS = 2.0
QUOTE_CHARS = 300


def feedback_prompt(attempts: list[Message], intro: str | None) -> str | None:
    """Return the attempts with feedback under the intro, or None if none have any."""
    flagged = [attempt for attempt in attempts if attempt.metadata.get("feedback")]
    if not flagged or not intro:
        return None
    shown = [
        f"<earlier_response>\n{attempt.display_text}\n</earlier_response>\n"
        f"<feedback>\n{attempt.metadata['feedback']}\n</feedback>"
        for attempt in flagged
    ]
    body = "\n\n".join([intro, *shown])
    return f"<instruct>\n{body}\n</instruct>"


@dataclass
class StageResult:
    """One candidate's output, with the config behind it."""

    content: str
    config: Config
    notes: str | None = None

    def as_candidate(self) -> dict[str, Any]:
        return {
            "content": self.content,
            **({"notes": self.notes} if self.notes else {}),
        }


@dataclass
class Drafts:
    """The response stage's output for one candidate, one result per draft."""

    results: list[StageResult]

    @property
    def contents(self) -> list[str]:
        return [result.content for result in self.results]

    def as_candidate(self) -> dict[str, Any]:
        if len(self.results) == 1:
            return self.results[0].as_candidate()
        return {"drafts": self.contents}


@dataclass
class Generation:
    """A turn's output; `trial` holds every candidate when a stage ran a trial."""

    content: str
    display: str
    drafts: list[str] = field(default_factory=list)
    editor_notes: str | None = None
    trial: dict[str, Any] | None = None
    models: dict[str, str] = field(default_factory=dict)

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            **({"draft": self.drafts[0]} if len(self.drafts) == 1 else {}),
            **({"drafts": self.drafts} if len(self.drafts) > 1 else {}),
            **({"editor_notes": self.editor_notes} if self.editor_notes else {}),
        }


@dataclass
class _Turn:
    """What a turn's requests share."""

    messages: list[Message]
    stats: TurnStats
    telemetry: Telemetry
    session_id: str


class Generator:
    """Runs the stages of a turn and tracks its pending request."""

    def __init__(self, telemetry: Telemetry, record_requests: bool = True) -> None:
        self._telemetry = telemetry
        self._record_requests = record_requests
        self._task: asyncio.Task | None = None
        self._cache_written: dict[tuple[str, int], float] = {}

    @property
    def busy(self) -> bool:
        return self._task is not None

    def cancel(self) -> bool:
        """Cancel the pending request, returning whether there was one."""
        if not self._task:
            return False
        self._task.cancel()
        self._task = None
        return True

    async def generate(
        self,
        config: Config,
        messages: list[Message],
        stats: TurnStats,
        *,
        session_id: str,
        conversation: int | None = None,
        raw: bool = False,
        drafts: list[str] | None = None,
        feedback: str | None = None,
        editor_feedback: str | None = None,
    ) -> Generation:
        """Run a turn on the messages, adding each request to `stats` as it ends.

        A raw turn skips the injected prompt, required tags and editor, and uses
        the alt effort. Given drafts, skip the response stage and edit them
        instead. Given feedback, add it to the response stage's injected prompt,
        and given editor_feedback, add it to the editor's instruction."""
        if self._record_requests:
            RequestRecorder().reset()
        telemetry = self._telemetry.scoped(
            turn=secrets.token_hex(6), conversation=conversation, action=stats.action
        )
        turn = _Turn(messages, stats, telemetry, session_id)
        record = telemetry.start(kind="turn")
        try:
            generation = await self._generate(
                config,
                turn,
                raw=raw,
                drafts=drafts,
                feedback=feedback,
                editor_feedback=editor_feedback,
            )
        except BaseException as err:
            stats.duration_ms = record.fail(err)["duration_ms"]
            raise
        row = record.ok(
            cost=stats.cost,
            plan_cost=stats.plan_cost,
            chars=len(generation.display),
        )
        stats.duration_ms = row["duration_ms"]
        return generation

    async def _generate(
        self,
        config: Config,
        turn: _Turn,
        *,
        raw: bool,
        drafts: list[str] | None,
        feedback: str | None,
        editor_feedback: str | None,
    ) -> Generation:
        stages: dict[trials.Stage, trials.TrialRun[Any]] = {}
        models: dict[str, str] = {}
        result: StageResult | None = None
        if drafts is None:
            response = await self._run_stage(
                RESPONSE,
                config,
                partial(self._draft, turn=turn, raw=raw, feedback=feedback),
            )
            stages[RESPONSE] = response
            result = response.result.results[0]
            config = result.config
            models[RESPONSE.name] = config.model
            drafts = response.result.contents

        edits = not raw and bool(config.post_process_prompt)
        if edits:
            edited = await self._run_stage(
                POST_PROCESS,
                config,
                partial(self._edit, turn=turn, drafts=drafts, feedback=editor_feedback),
            )
            stages[POST_PROCESS] = edited
            result = edited.result
            models[POST_PROCESS.name] = result.config.post_process_model
        elif result is None:
            raise ValueError("Editing drafts needs a post-processing prompt")

        display = strip_tags(result.content)
        if not display:
            raise ResponseFormatError("No displayable content")
        return Generation(
            result.content,
            display,
            drafts if edits else [],
            result.notes,
            _trial(stages),
            models,
        )

    async def _run_stage[T](
        self,
        stage: trials.Stage,
        config: Config,
        execute: Callable[[Config, str | None], Awaitable[T]],
    ) -> trials.TrialRun[T]:
        self._task = task = asyncio.create_task(trials.run(config, stage, execute))
        try:
            return await task
        finally:
            if self._task is task:
                self._task = None

    async def _complete(
        self,
        turn: _Turn,
        stage: trials.Stage,
        body: dict[str, Any],
        alias: str | None,
        label: str | None = None,
    ) -> ChatCompletion:
        """Send the request and validate the reply, adding it to the turn's stats."""
        record = turn.telemetry.start(
            kind="request",
            stage=stage.name,
            model=body["model"],
            candidate=alias,
            draft=int(label) if label else None,
        )
        completion = None
        try:
            completion = await llm.send(body, on_retry=record.retried)
            if self._record_requests:
                key = stage.request_key(alias, label)
                RequestRecorder().record(body, completion.response, key)
            completion.validate()
        except BaseException as err:
            if completion is None:
                record.fail(err)
            else:
                turn.stats.requests.append(
                    record.fail(err, **completion.request_fields())
                )
            raise
        turn.stats.requests.append(record.ok(**completion.request_fields()))
        return completion

    async def _draft(
        self,
        config: Config,
        alias: str | None,
        *,
        turn: _Turn,
        raw: bool,
        feedback: str | None,
    ) -> Drafts:
        """Generate every draft the editor will see, or one if it will not run."""
        count = 1 if raw else config.post_process_drafts
        labels = [None] if count == 1 else [str(i) for i in range(1, count + 1)]
        delay = 0.0 if self._cache_warm(config, turn) else CACHE_WRITE_SECONDS

        async def respond(label: str | None, delay: float = 0.0) -> StageResult:
            await asyncio.sleep(delay)
            return await self._respond(config, alias, label, turn, raw, feedback)

        results = await asyncio.gather(
            respond(labels[0]), *(respond(label, delay) for label in labels[1:])
        )
        return Drafts(list(results))

    def _cache_warm(self, config: Config, turn: _Turn) -> bool:
        """Return whether the prompt had a response request within the TTL."""
        written = self._cache_written.get(_cache_key(config, turn))
        return written is not None and time.monotonic() - written < CACHE_TTL_SECONDS

    async def _respond(
        self,
        config: Config,
        alias: str | None,
        label: str | None,
        turn: _Turn,
        raw: bool,
        feedback: str | None,
    ) -> StageResult:
        body = llm.build_body(
            config,
            turn.messages,
            session_id=turn.session_id,
            params=config.alt_api_params if raw else None,
            injected_prompt=not raw,
            feedback=feedback,
        )
        completion = await self._complete(turn, RESPONSE, body, alias, label)
        self._cache_written[_cache_key(config, turn)] = time.monotonic()
        content = _transform(
            completion.content,
            config,
            f"Generator ({_short(config.model)})",
            required=not raw,
        )
        return StageResult(content, config)

    async def _edit(
        self,
        config: Config,
        alias: str | None,
        *,
        turn: _Turn,
        drafts: list[str],
        feedback: str | None,
    ) -> StageResult:
        """Re-generate the drafts under the post-processing prompt and any feedback."""
        if len(drafts) == 1:
            tagged = f"<draft>\n{drafts[0]}\n</draft>"
        else:
            tagged = "\n\n".join(
                f"<draft_{i}>\n{draft}\n</draft_{i}>"
                for i, draft in enumerate(drafts, start=1)
            )
        instruction = f"<instruct>\n{config.post_process_prompt}\n</instruct>"
        if feedback:
            instruction += f"\n\n{feedback}"
        body = llm.build_body(
            config,
            [
                *turn.messages,
                Message("assistant", tagged),
                Message("user", instruction),
            ],
            session_id=turn.session_id,
            params=config.post_process_params,
            injected_prompt=False,
            include_images=config.post_process_supports_images,
        )
        completion = await self._complete(turn, POST_PROCESS, body, alias)
        notes, content = extract_tag(completion.content, "assessment")
        content = _transform(
            content, config, f"Editor ({_short(config.post_process_model)})"
        )
        return StageResult(content, config, notes)


def _transform(content: str, config: Config, source: str, required: bool = True) -> str:
    """Transform a reply, naming its source and quoting it if it is malformed."""
    try:
        return transform_response(
            content,
            config.response_patterns,
            config.required_response_tags if required else None,
        )
    except ResponseFormatError as err:
        quote = " ".join(content.split())
        if len(quote) > QUOTE_CHARS:
            quote = quote[:QUOTE_CHARS].rstrip() + "…"
        raise ResponseFormatError(f'{source}: {err}. It said: "{quote}"') from err


def _short(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def _cache_key(config: Config, turn: _Turn) -> tuple[str, int]:
    return (turn.session_id, hash(config.system_prompt))


def _trial(stages: dict[trials.Stage, trials.TrialRun[Any]]) -> dict[str, Any] | None:
    """Record every stage's candidates, or None if no stage ran a trial."""
    if not any(trial.selected for trial in stages.values()):
        return None
    record: dict[str, Any] = {}
    for stage, trial in stages.items():
        if trial.selected:
            record[stage.name] = {
                "selected": trial.selected,
                "candidates": {
                    alias: result.as_candidate()
                    for alias, result in trial.outputs.items()
                },
            }
        else:
            record[stage.name] = trial.result.as_candidate()
    return record
