"""livekit-plugins-moss against a scripted MOSS-Live server.

The event sequences follow what the real /v1/realtime sent in recorded sessions: a tool call in
the middle of a reply, a barge-in, and a client delegation with its progress and result.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from aiohttp import WSMsgType, web

from livekit import rtc
from livekit.agents import APIConnectOptions, llm, utils
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.plugins import moss

pytestmark = pytest.mark.unit

RUN = "run-1"
DELEGATION = "dlg_1"


class FakeMoss:
    """Answers the handshake and tool results like MOSS; everything else is the test's script."""

    def __init__(self) -> None:
        self.received: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.audio_bytes = 0
        self.ws: web.WebSocketResponse | None = None
        self.connected = asyncio.Event()
        self.usage: dict[str, Any] = {}  # the receipt session.closed carries
        self.connections = 0
        self.closes = 0
        self.auto_close = True

    async def handler(self, request: web.Request) -> web.WebSocketResponse:
        assert request.headers["Authorization"] == "Bearer test-key"
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.ws = ws
        self.connections += 1
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                self.audio_bytes += len(msg.data)
                continue
            event = json.loads(msg.data)
            action = event["action"]
            if action == "attach_session":
                delegation = (event.get("delegation") or {}).get("type", "none")
                await self.send("session_attached", session_id="s-1", delegation=delegation)
            elif action == "session.update":
                await self.send("session.updated", error="", tools=[])
            elif action == "media.configure":
                await self.send("media.configured", error="", playback="server")
            elif action == "media.output.configure":
                await self.send("media.output.configured")
            elif action == "mic_state":
                self.connected.set()
            elif action == "conversation.item.create":
                await self.send(
                    "conversation.item.created", item={"call_id": event["item"]["call_id"]}
                )
            elif action == "session.close":
                self.closes += 1
                if self.auto_close:
                    await self.send("session.closed", session_id="s-1", usage=self.usage)
                    await ws.close()
            self.received.put_nowait(event)
        return ws

    async def send(self, action: str, **data: Any) -> None:
        assert self.ws is not None
        await self.ws.send_str(json.dumps({"action": action, "data": data}, ensure_ascii=False))

    async def send_audio(self, run_id: str, samples: int) -> None:
        assert self.ws is not None
        await self.send("response.audio.context", run_id=run_id, chunk_id="1", turn_id="1")
        await self.ws.send_bytes(b"\x01\x00" * samples)

    async def expect(self, action: str) -> dict[str, Any]:
        """The next message the plugin sent with this action; earlier ones are skipped."""
        return await self.expect_any((action,))

    async def expect_any(self, actions: tuple[str, ...]) -> dict[str, Any]:
        while True:
            event = await asyncio.wait_for(self.received.get(), 5)
            if event["action"] in actions:
                return event


@pytest.fixture(autouse=True)
async def _http_context() -> AsyncIterator[None]:
    async with utils.http_context.open():
        yield


@pytest.fixture
async def server() -> AsyncIterator[tuple[FakeMoss, str]]:
    fake = FakeMoss()
    app = web.Application()
    app.router.add_get("/v1/realtime", fake.handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield fake, f"ws://127.0.0.1:{port}/v1/realtime"
    finally:
        await runner.cleanup()


async def start(
    server: tuple[FakeMoss, str], **options: Any
) -> tuple[FakeMoss, moss.RealtimeSession, asyncio.Queue[llm.GenerationCreatedEvent]]:
    fake, url = server
    model = moss.RealtimeModel(api_key="test-key", base_url=url, **options)
    session = model.session()
    generations: asyncio.Queue[llm.GenerationCreatedEvent] = asyncio.Queue()
    session.on("generation_created", generations.put_nowait)
    await asyncio.wait_for(fake.connected.wait(), 5)
    return fake, session, generations


async def read(generation: llm.GenerationCreatedEvent) -> tuple[str, int, list[llm.FunctionCall]]:
    """Everything a generation carries, once the plugin closes it: text, audio samples, calls."""

    async def messages() -> tuple[str, int]:
        text, samples = "", 0
        async for message in generation.message_stream:
            texts = [t async for t in message.text_stream]
            frames: list[rtc.AudioFrame] = [f async for f in message.audio_stream]
            text += "".join(texts)
            samples += sum(f.samples_per_channel for f in frames)
        return text, samples

    async def calls() -> list[llm.FunctionCall]:
        return [call async for call in generation.function_stream]

    (text, samples), function_calls = await asyncio.wait_for(asyncio.gather(messages(), calls()), 5)
    return text, samples, function_calls


async def test_handshake_and_configuration(server: tuple[FakeMoss, str]) -> None:
    fake, session, _ = await start(server, delegate_tool="delegate_task", voice="v-1")

    @llm.function_tool
    async def task_status() -> str:
        """What the background is doing."""
        return "idle"

    @llm.function_tool
    async def delegate_task(task: str) -> str:
        """Run a task in the background."""
        return task

    attach = await fake.expect("attach_session")
    assert attach["delegation"] == {"type": "client"}
    assert (await fake.expect("media.configure"))["playback"] == "server"
    assert (await fake.expect("change_voice"))["voice_name"] == "v-1"

    await session.update_instructions("说中文")
    assert (await fake.expect("session.update"))["session"] == {"instructions": "说中文"}
    await session.update_tools([task_status, delegate_task])
    tools = (await fake.expect("session.update"))["session"]["tools"]
    # the delegate tool runs MOSS's delegations; the model never calls it itself
    assert [t["name"] for t in tools] == ["task_status"]

    for _ in range(10):  # 100 ms at 48 kHz
        session.push_audio(rtc.AudioFrame(b"\0\0" * 480, 48000, 1, 480))
    await asyncio.sleep(0.2)
    # 16 kHz in 20 ms frames, less what the resampler still holds
    assert fake.audio_bytes % 640 == 0 and 3 * 640 <= fake.audio_bytes <= 5 * 640

    await session.aclose()
    await fake.expect("session.close")


async def test_reply_continues_after_a_tool_call(server: tuple[FakeMoss, str]) -> None:
    fake, session, generations = await start(server)

    await fake.send("response.created", run_id=RUN, turn_id="1", kind="speech")
    await fake.send_audio(RUN, 4800)
    await fake.send("output.transcript.updated", run_id=RUN, text="我看下时间。", turn_id="1")
    call = {"call_id": "call_1", "name": "get_time", "arguments": "{}", "response_id": RUN}
    await fake.send("response.function_call_arguments.done", **call)
    await fake.send(
        "response.done", response={"id": RUN, "output": [{**call, "type": "function_call"}]}
    )
    # the run goes on before the tool result; that part waits for the result to go out
    await fake.send_audio(RUN, 2400)

    first = await generations.get()
    assert not first.user_initiated
    text, samples, calls = await read(first)  # ends at response.done, so the tool can run
    assert (text, samples, [c.call_id for c in calls]) == ("我看下时间。", 4800, ["call_1"])
    assert generations.empty()

    ctx = session.chat_ctx
    ctx.items.append(llm.FunctionCall(call_id="call_1", name="get_time", arguments="{}"))
    ctx.items.append(
        llm.FunctionCallOutput(call_id="call_1", name="get_time", output="18:35", is_error=False)
    )
    await session.update_chat_ctx(ctx)
    item = (await fake.expect("conversation.item.create"))["item"]
    assert (item["call_id"], item["output"]) == ("call_1", "18:35")
    assert (await fake.expect("response.create"))["response"] == {"call_ids": ["call_1"]}

    await fake.send(
        "output.transcript.updated", run_id=RUN, text="我看下时间。现在六点半。", turn_id="1"
    )
    await fake.send("response.audio.done", run_id=RUN, turn_id="1")
    await fake.send(
        "output.transcript.done", run_id=RUN, text="我看下时间。现在六点半。", turn_id="1"
    )
    await fake.send("response.ended", run_id=RUN, status="completed", turn_id="1")
    second = await generations.get()
    assert await read(second) == ("现在六点半。", 2400, [])

    await session.aclose()


async def test_user_speech_interrupts_only_when_moss_says_so(server: tuple[FakeMoss, str]) -> None:
    fake, session, generations = await start(server)
    events: asyncio.Queue[str] = asyncio.Queue()
    session.on("input_speech_started", lambda _: events.put_nowait("started"))
    session.on("input_speech_stopped", lambda _: events.put_nowait("stopped"))

    await fake.send("response.created", run_id=RUN, turn_id="1", kind="speech")
    await fake.send_audio(RUN, 4800)
    generation = await generations.get()
    # a voice while the reply plays is not an interruption until MOSS stops the reply
    await fake.send("input.speech.started")
    await asyncio.sleep(0.1)
    assert events.empty()
    await fake.send("response.audio.stop", run_id=RUN, reason="barge-in", turn_id="1")
    assert await asyncio.wait_for(events.get(), 5) == "started"
    await fake.send_audio(RUN, 4800)  # sent before the stop reached the server: dropped
    await fake.send("response.interrupted", run_id=RUN, reason="barge-in", turn_id="1")
    assert (await read(generation))[1] == 4800
    await fake.send("input.speech.stopped")
    assert await asyncio.wait_for(events.get(), 5) == "stopped"

    # with no reply running, a voice is the user's turn at once
    await fake.send("input.speech.started")
    assert await asyncio.wait_for(events.get(), 5) == "started"

    await session.aclose()


async def test_delegation_runs_the_delegate_tool(
    server: tuple[FakeMoss, str], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="livekit.plugins.moss")
    fake, session, generations = await start(server, delegate_tool="delegate_task")

    @llm.function_tool
    async def delegate_task(task: str) -> str:
        """Run a task in the background."""
        return task

    await session.update_tools([delegate_task])
    await fake.send(
        "session.delegation.created",
        delegation={"id": DELEGATION, "target": "client", "type": "delegation"},
        objective="整理桌面截图",
        context=[{"role": "user", "content": "帮我整理截图"}],
    )
    _, _, calls = await read(await generations.get())
    assert [(c.call_id, c.name) for c in calls] == [(DELEGATION, "delegate_task")]
    assert json.loads(calls[0].arguments)["task"].startswith("整理桌面截图")
    assert "用户：帮我整理截图" in json.loads(calls[0].arguments)["task"]

    # what an async tool reports, as the framework hands it over
    # the framework syncs only the outputs; ctx.update() marks the call the plugin handed over
    ctx = session.chat_ctx
    calls[0].extra["__livekit_agents_tool_non_blocking"] = True
    reports = [
        (DELEGATION, "开始了", False, False),
        (f"{DELEGATION}_update_1", "找到 12 张", False, False),
        (f"{DELEGATION}_update_2", "正在移动", True, False),
        (f"{DELEGATION}_final", "整理好了", True, False),
    ]
    sent = []
    for call_id, output, reply, error in reports:
        ctx.items.append(
            llm.FunctionCallOutput(
                call_id=call_id,
                name="delegate_task",
                output=output,
                is_error=error,
                reply_required=reply,
            )
        )
        await session.update_chat_ctx(ctx)
        sent.append(await fake.expect_any(("session.thinking.append", "session.commentary.append")))
    assert [(e["action"], e["content"], e["status"]) for e in sent] == [
        ("session.thinking.append", "开始了", "in_progress"),
        ("session.thinking.append", "找到 12 张", "in_progress"),
        ("session.commentary.append", "正在移动", "in_progress"),
        ("session.commentary.append", "整理好了", "completed"),
    ]
    assert all(e["delegation_id"] == DELEGATION for e in sent)

    await session.aclose()
    for stage in ("delegation.received", "delegation.emitted", "delegation.output", "sent"):
        assert any(
            f"moss.{stage} " in line and "ref=e5f525e9f250" in line for line in caplog.messages
        )
    assert "received=1 emitted=1 pending=0" in caplog.text
    for private in (
        DELEGATION,
        "test-key",
        "整理桌面截图",
        "帮我整理截图",
        "整理好了",
        "找到 12 张",
    ):
        assert private not in caplog.text


async def test_delegation_rejections_are_distinct_from_no_event(
    server: tuple[FakeMoss, str], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="livekit.plugins.moss")
    fake, session, generations = await start(server, delegate_tool="delegate_task")
    await fake.send("session.delegation.created", objective="private objective")
    await fake.send("error", error={"code": "invalid", "message": "private message"})
    await fake.send("session.delegation.created", delegation={"id": DELEGATION})
    await fake.expect("session.delegation.cancel")
    await session.aclose()
    assert generations.empty()
    assert "reason=invalid_id" in caplog.text and "reason=missing_tool" in caplog.text
    assert "received=2 emitted=0 pending=0 errors=1" in caplog.text
    assert "private" not in caplog.text and DELEGATION not in caplog.text


@pytest.mark.parametrize(
    ("output", "reply_required", "is_error", "expected"),
    [
        ("任务已取消", False, False, ("session.delegation.cancel", None)),
        ("网络不通", True, True, ("session.commentary.append", "failed")),
        ("整理好了", True, False, ("session.commentary.append", "completed")),
    ],
)
async def test_delegation_end(
    server: tuple[FakeMoss, str],
    output: str,
    reply_required: bool,
    is_error: bool,
    expected: tuple[str, str | None],
) -> None:
    fake, session, generations = await start(server, delegate_tool="delegate_task")

    @llm.function_tool
    async def delegate_task(task: str) -> str:
        """Run a task in the background."""
        return task

    await session.update_tools([delegate_task])
    await fake.send("session.delegation.created", delegation={"id": DELEGATION}, objective="x")
    _, _, calls = await read(await generations.get())

    # a tool that returns without ctx.update() first: its only output, under the call's own id,
    # is how the delegation ends
    ctx = session.chat_ctx
    ctx.items.append(
        llm.FunctionCallOutput(
            call_id=DELEGATION,
            name="delegate_task",
            output=output,
            is_error=is_error,
            reply_required=reply_required,
        )
    )
    await session.update_chat_ctx(ctx)
    event = await fake.expect_any(
        ("session.delegation.cancel", "session.commentary.append", "session.thinking.append")
    )
    assert (event["action"], event.get("status")) == expected
    assert event["delegation_id"] == DELEGATION

    await session.aclose()


async def test_observe_connections(server: tuple[FakeMoss, str]) -> None:
    fake, url = server
    epoch, started = time.time(), time.monotonic()
    session = moss.RealtimeModel(api_key="test-key", base_url=url).session()
    updates: asyncio.Queue[moss.ConnectionSnapshot] = asyncio.Queue()
    session.observe_connections(updates.put_nowait)
    attached = await asyncio.wait_for(updates.get(), 2)
    assert epoch <= attached.timestamp <= time.time()
    assert started <= attached.started_at <= time.monotonic()
    assert attached.paused_at is attached.stopped_at is None
    await fake.send("session.paused")
    paused = await asyncio.wait_for(updates.get(), 2)
    assert paused.paused_at is not None and paused.paused_at >= attached.started_at
    assert paused.paused_seconds == 0
    replay: list[moss.ConnectionSnapshot] = []
    unsubscribe = session.observe_connections(replay.append)
    assert replay == [paused]
    unsubscribe()
    unsubscribe()
    await fake.send("session.resumed", paused_ms=9684)
    resumed = await asyncio.wait_for(updates.get(), 2)
    assert resumed.paused_seconds == 9.684 and resumed.paused_at is None
    await fake.send("session.paused")
    again = await asyncio.wait_for(updates.get(), 2)
    await session.aclose()
    stopped = updates.get_nowait()
    assert stopped.paused_at == again.paused_at and stopped.paused_seconds == 9.684
    assert stopped.stopped_at is not None and resumed.stopped_at is None
    assert updates.empty() and replay == [paused]


async def test_recycle_waits_for_receipt(
    server: tuple[FakeMoss, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(moss.realtime, "_MAX_CONNECTION_SECONDS", 0)
    fake, session, _ = await start(server)
    fake.auto_close = False
    reported: list[RealtimeModelMetrics] = []
    session.on("metrics_collected", reported.append)
    snapshots: list[moss.ConnectionSnapshot] = []
    session.observe_connections(snapshots.append)
    await fake.expect("session.close")
    assert snapshots[-1].stopped_at is not None
    assert not any(m.estimated for m in reported)
    monkeypatch.setattr(moss.realtime, "_MAX_CONNECTION_SECONDS", 3300)
    fake.connected.clear()
    await fake.send("session.closed", usage={"audio_duration_ms": 1234})
    await asyncio.wait_for(fake.connected.wait(), 2)
    fake.auto_close = True
    fake.usage = {"audio_duration_ms": 500}
    await session.aclose()
    # attach, stop, the receipt's fields; then the same for the second connection
    assert [(s.request_id, s.reported) for s in snapshots] == [
        (f"s-1#{n}", reported)
        for n in (1, 2)
        for reported in (frozenset(), frozenset(), frozenset({"session_duration"}))
    ]
    assert [
        (m.request_id, m.timestamp, m.session_duration)
        for m in reported
        if m.session_duration or m.estimated
    ] == [
        (snapshots[0].request_id, snapshots[0].timestamp, 1.234),
        (snapshots[3].request_id, snapshots[3].timestamp, 0.5),
    ]


@pytest.mark.parametrize("disconnect", [False, True])
async def test_shutdown_during_recycle(
    server: tuple[FakeMoss, str], monkeypatch: pytest.MonkeyPatch, disconnect: bool
) -> None:
    monkeypatch.setattr(moss.realtime, "_MAX_CONNECTION_SECONDS", 0)
    if not disconnect:
        monkeypatch.setattr(moss.realtime, "_CLOSE_TIMEOUT", 0.1)
    fake, session, _ = await start(server)
    fake.auto_close = False
    reported: list[RealtimeModelMetrics] = []
    session.on("metrics_collected", reported.append)
    snapshots: list[moss.ConnectionSnapshot] = []
    session.observe_connections(snapshots.append)
    await fake.expect("session.close")
    shutdown = asyncio.gather(session.aclose(), session.aclose())
    if disconnect:
        assert fake.ws is not None
        await fake.ws.close()
    await asyncio.wait_for(shutdown, 2)
    assert fake.closes == fake.connections == 1
    stopped = snapshots[-1]
    assert stopped.stopped_at is not None
    estimates = [m for m in reported if m.estimated]
    assert len(estimates) == 1
    assert estimates[0].session_duration == stopped.stopped_at - stopped.started_at


async def test_closing_reports_the_usage_receipt_once(server: tuple[FakeMoss, str]) -> None:
    fake, session, _ = await start(server)
    fake.usage = {"audio_duration_ms": 12986, "video_duration_ms": 0, "web_search_count": 2}
    reported: list[RealtimeModelMetrics] = []
    session.on("metrics_collected", reported.append)

    await session.aclose()
    usage = [m for m in reported if m.session_duration or m.estimated]
    assert len(usage) == 1
    assert (usage[0].session_duration, usage[0].web_search_count) == (12.986, 2)
    assert not usage[0].estimated
    assert usage[0].request_id == "s-1#1"
    assert usage[0].metadata and usage[0].metadata.model_provider == "MOSS"


async def test_a_lost_connection_reports_its_length(
    server: tuple[FakeMoss, str], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="livekit.plugins.moss")
    options = APIConnectOptions(max_retry=3, retry_interval=0.1, timeout=5)
    fake, session, _ = await start(server, conn_options=options)
    reported: list[RealtimeModelMetrics] = []
    session.on("metrics_collected", reported.append)
    await fake.send("session.delegation.created", delegation={"id": DELEGATION})
    await asyncio.sleep(0.3)

    # MOSS drops the connection without a receipt; the plugin reattaches to the same session
    fake.connected.clear()
    assert fake.ws is not None
    await fake.ws.close()
    await asyncio.wait_for(fake.connected.wait(), 5)
    assert fake.connections == 2
    lost = [m for m in reported if m.estimated]
    assert len(lost) == 1 and lost[0].request_id == "s-1#1"
    assert 0.3 <= lost[0].session_duration < 2

    # the second connection ends normally, with its own receipt
    fake.usage = {"audio_duration_ms": 500, "video_duration_ms": 0, "web_search_count": 0}
    await session.aclose()
    first, second = [line for line in caplog.messages if line.startswith("moss.closed ")]
    assert "received=1 emitted=0" in first and "received=0 emitted=0" in second
    assert first.split()[1] != second.split()[1]
    assert [
        (m.request_id, m.session_duration, m.estimated) for m in reported if m.session_duration
    ] == [
        ("s-1#1", lost[0].session_duration, True),
        ("s-1#2", 0.5, False),
    ]


@pytest.mark.parametrize(
    ("usage", "reported", "estimated"),
    [
        ({"audio_duration_ms": 500}, {"session_duration"}, False),
        (
            {"audio_duration_ms": 500, "video_duration_ms": None, "web_search_count": 1},
            {"session_duration", "web_search_count"},
            False,
        ),
        ({"audio_duration_ms": None}, set(), True),
    ],
)
async def test_a_receipt_reports_only_what_moss_reported(
    server: tuple[FakeMoss, str], usage: dict[str, Any], reported: set[str], estimated: bool
) -> None:
    fake, session, _ = await start(server)
    fake.usage = usage
    metrics: list[RealtimeModelMetrics] = []
    session.on("metrics_collected", metrics.append)
    snapshots: list[moss.ConnectionSnapshot] = []
    session.observe_connections(snapshots.append)
    await session.aclose()
    (metric,) = [m for m in metrics if m.request_id]
    assert metric.estimated is estimated
    assert snapshots[-1].reported == reported
    if not estimated:
        assert metric.session_duration == 0.5
