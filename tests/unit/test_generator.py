import asyncio
from typing import Any, cast
from unittest.mock import Mock

import pytest

from src.generator import RESPONSE, Drafts, Generator, StageResult
from src.telemetry import Telemetry


def result(content: str) -> StageResult:
    return StageResult(content, cast(Any, None), cast(Any, None))


class TestDrafts:
    def test_one_draft_records_its_content(self):
        assert Drafts([result("One")]).as_candidate() == {"content": "One"}

    def test_several_drafts_record_a_list(self):
        drafts = Drafts([result("One"), result("Two")])
        assert drafts.contents == ["One", "Two"]
        assert drafts.as_candidate() == {"drafts": ["One", "Two"]}


@pytest.mark.asyncio
async def test_a_cancelled_stage_leaves_the_next_one_tracked():
    generator = Generator(Mock(), Telemetry())
    context = cast(Any, Mock(candidates=lambda _scope: []))
    release = asyncio.Event()

    async def wait(_context: Any, _alias: str | None) -> None:
        await release.wait()

    first = asyncio.create_task(generator._run_stage(RESPONSE, context, wait))
    await asyncio.sleep(0)
    generator.cancel()
    second = asyncio.create_task(generator._run_stage(RESPONSE, context, wait))
    with pytest.raises(asyncio.CancelledError):
        await first

    assert generator.busy
    release.set()
    await second
    assert not generator.busy
