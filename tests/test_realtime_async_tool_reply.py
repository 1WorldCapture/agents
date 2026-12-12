"""An async tool's result reaches a realtime session once, and only a model that does not answer
tool output itself is asked for a reply to it.

A model with ``auto_tool_reply_generation`` speaks about the result when it receives it; a
``generate_reply`` on top would say it a second time.
"""

from __future__ import annotations

import asyncio

import pytest

from livekit.agents import Agent, AgentSession, RunContext, function_tool, utils
from livekit.agents.llm import FunctionCall, GenerationCreatedEvent, MessageGeneration

from .fake_io import FakeAudioOutput
from .fake_realtime import FakeRealtimeModel, fake_capabilities

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


@pytest.mark.parametrize("auto_reply", [True, False])
async def test_async_tool_result_is_answered_once(auto_reply: bool) -> None:
    release = asyncio.Event()

    class ToolAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")

        @function_tool
        async def research(self, ctx: RunContext) -> str:
            """Research something in the background."""
            await ctx.update("started", silent=True)
            await release.wait()
            return "found it"

    model = FakeRealtimeModel(capabilities=fake_capabilities(auto_tool_reply_generation=auto_reply))
    async with AgentSession(llm=model) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(ToolAgent())
        rt = model.active_session

        session.generate_reply()
        while not rt._reply_futs:
            await asyncio.sleep(0)
        message_ch = utils.aio.Chan[MessageGeneration]()
        function_ch = utils.aio.Chan[FunctionCall]()
        message_ch.close()
        function_ch.send_nowait(FunctionCall(call_id="1", name="research", arguments="{}"))
        function_ch.close()
        rt._reply_futs[0].set_result(
            GenerationCreatedEvent(
                message_stream=message_ch, function_stream=function_ch, user_initiated=True
            )
        )

        def outputs() -> dict[str, bool]:
            return {
                item.call_id: item.reply_required
                for item in rt.chat_ctx.items
                if item.type == "function_call_output"
            }

        while "1" not in outputs():
            await asyncio.sleep(0.05)
        assert outputs() == {"1": False}  # the silent update released the turn without a reply
        replies_before = rt.generate_reply_calls

        release.set()
        while "1_final" not in outputs():
            await asyncio.sleep(0.05)
        assert outputs()["1_final"] is True
        await asyncio.sleep(2)  # the deferred reply waits for the session to go idle

        assert rt.generate_reply_calls - replies_before == (0 if auto_reply else 1)
