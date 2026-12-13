# Copyright 2026 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MOSS-Live (``/v1/realtime``) as a LiveKit realtime model.

What MOSS does differently from the OpenAI-style realtime APIs, and how this plugin maps it:

* A reply that calls a tool keeps its ``run_id`` across the call: the model says a sentence, the
  call arrives with ``response.done``, and the answer after the tool result continues the same run
  once the client sends ``response.create(call_ids)``. The framework plays a generation to its end
  before it returns tool results, so the generation ends at ``response.done``, and the rest of the
  run, held back until the results go out, opens a new generation.
* MOSS decides itself when the user's speech takes the floor: ``input.speech.started`` is a voice,
  ``response.audio.stop`` (``barge-in``) is an interruption. While a reply runs, the framework hears
  of the user's speech only at the interruption.
* Audio plays at the server's pace (``media.configure playback=server``), so no playback receipts.
* MOSS bills each connection by its length and sends the usage once, in ``session.closed``. Each
  connection reports a ``RealtimeModelMetrics`` with that receipt; one that ends without it (a lost
  connection or a close timeout) reports its own length with ``estimated=True``.
* Client delegation (``delegate_tool``): MOSS decides when a task goes to the background and sends
  ``session.delegation.created``. The plugin calls ``delegate_tool`` for it, a tool the agent runs
  asynchronously (``ctx.update()``), and maps what the tool reports back:

  ======================================  ==============================================
  tool output                             MOSS
  ======================================  ==============================================
  ``ctx.update(msg, silent=True)``        ``session.thinking.append``
  ``ctx.update(msg)``                     ``session.commentary.append`` (in_progress)
  the returned result                     ``session.commentary.append`` (completed)
  a raised error                          ``session.commentary.append`` (failed)
  ``None`` (nothing to say)               ``session.delegation.cancel``
  ======================================  ==============================================

  MOSS speaks completed results itself, so the model declares ``auto_tool_reply_generation``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import math
import os
import re
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import aiohttp

from livekit import rtc
from livekit.agents import APIConnectionError, llm, utils
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given

from .log import logger

DEFAULT_BASE_URL = "wss://api.mosi.cn/v1/realtime"
DEFAULT_MODEL = "moss-live-1.1"
API_KEY_ENV = "MOSS_API_KEY"

INPUT_RATE = 16000
OUTPUT_RATE = 48000
_INPUT_FRAME_SAMPLES = INPUT_RATE // 50  # MOSS wants 20 ms frames at real-time speed
# a connection lasts at most 60 minutes; reconnect to the same session a little before
_MAX_CONNECTION_SECONDS = 55 * 60
_CLOSE_TIMEOUT = 5.0
_HANDSHAKE_TIMEOUT = 15.0
_REPLY_TIMEOUT = 10.0
_MAX_APPEND_CHARS = 2000  # one thinking/commentary append
_TOOL_SUFFIX = re.compile(r"^(?P<base>.+?)(?:_update_\d+|(?P<final>_final))?$")
_PROTOCOL_ACTION = re.compile(
    r"session_attached|error|(?:session|response|input|output|media|conversation)\.[a-z_.]{1,48}"
)
# the framework marks a call whose tool released the turn with ctx.update() before returning
_NON_BLOCKING = "__livekit_agents_tool_non_blocking"


def _ref(value: object) -> str:
    if not isinstance(value, str) or not value:
        return "-"
    return hashlib.sha256(value.encode(errors="replace")).hexdigest()[:12]


@dataclass
class _Options:
    api_key: str
    base_url: str
    model: str
    persona: dict[str, str] | None
    voice: str | None
    reply_language: str | None
    scenario: dict[str, str] | None
    delegate_tool: str | None
    delivery_lead_ms: int | None
    conn_options: APIConnectOptions


class RealtimeModel(llm.RealtimeModel):
    """MOSS-Live as the ``llm`` of an ``AgentSession``: it hears, thinks, and speaks."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        persona: dict[str, str] | None = None,
        voice: str | None = None,
        reply_language: str | None = "zh",
        scenario: dict[str, str] | None = None,
        delegate_tool: str | None = None,
        delivery_lead_ms: int | None = 600,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """Create a MOSS-Live realtime model.

        Args:
            api_key: MOSS API key. Defaults to the ``MOSS_API_KEY`` environment variable.
            model: Model id, sent as the ``model`` query parameter.
            base_url: The realtime WebSocket endpoint.
            persona: ``{"name": ..., "prompt": ...}``; the agent's instructions go to the
                session's ``instructions`` separately.
            voice: MOSS voice id for ``change_voice``; None keeps the server default.
            reply_language: ``reply_language`` of the session, such as ``"zh"``.
            scenario: ``{"preset": ..., "description": ...}``, how readily the model takes turns.
            delegate_tool: Name of the agent's tool that runs MOSS client delegations. The tool
                takes one string argument, the task, and reports through ``ctx.update()``; give
                its toolset the update template ``"{message}"`` so MOSS gets the bare report. It
                is not offered to the model as a tool; None turns delegation off.
            delivery_lead_ms: How far ahead of playback the server may send audio. Less audio is
                buffered when the user interrupts; None keeps the server default.
            conn_options: Retries and timeouts of the connection.
        """
        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,  # MOSS cuts the transcript at its own playback estimate
                turn_detection=True,
                user_transcription=True,
                auto_tool_reply_generation=True,
                audio_output=True,
                manual_function_calls=False,
                mutable_chat_context=False,
                mutable_instructions=True,
                mutable_tools=True,
            )
        )
        key = (api_key or os.environ.get(API_KEY_ENV, "")).strip()
        if not key:
            raise ValueError(f"MOSS needs an API key: pass api_key= or set {API_KEY_ENV}")
        self._opts = _Options(
            api_key=key,
            base_url=base_url,
            model=model,
            persona=persona,
            voice=voice,
            reply_language=reply_language,
            scenario=scenario,
            delegate_tool=delegate_tool,
            delivery_lead_ms=delivery_lead_ms,
            conn_options=conn_options,
        )

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "MOSS"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        if turn_detection_disabled:
            logger.warning("MOSS takes turns itself; turn_detection_disabled is ignored")
        return RealtimeSession(self)

    async def aclose(self) -> None:
        pass


@dataclass
class _Message:
    message: llm.MessageGeneration
    text_ch: utils.aio.Chan[str]
    audio_ch: utils.aio.Chan[rtc.AudioFrame]


@dataclass
class _Generation:
    message_ch: utils.aio.Chan[llm.MessageGeneration]
    function_ch: utils.aio.Chan[llm.FunctionCall]
    message: _Message

    def close(self) -> None:
        self.message.text_ch.close()
        self.message.audio_ch.close()
        self.message_ch.close()
        self.function_ch.close()


@dataclass
class _Run:
    """One MOSS reply (``run_id``) from ``response.created`` to its end."""

    run_id: str
    generation: _Generation | None = None
    parts: int = 0
    text_sent: int = 0  # how much of the cumulative transcript the generations carried
    call_ids: set[str] = field(default_factory=set)
    held: bool = False  # waiting for tool results: the rest of the run is kept in `pending`
    pending: list[rtc.AudioFrame | str] = field(default_factory=list)
    stopped: bool = False


@dataclass(frozen=True, slots=True)
class ConnectionSnapshot:
    """One attachment, keyed like its final metrics. All times are seconds.

    timestamp is Unix time at attach. started_at, stopped_at and paused_at use
    time.monotonic(). paused_seconds counts only completed standby intervals.
    reported names the fields of the connection's final RealtimeModelMetrics that MOSS's
    receipt gave; the others are LiveKit's default zero, not a count of zero.
    """

    request_id: str
    timestamp: float
    started_at: float
    stopped_at: float | None = None
    paused_seconds: float = 0.0
    paused_at: float | None = None
    reported: frozenset[str] = frozenset()


class RealtimeSession(llm.RealtimeSession):
    def __init__(self, realtime_model: RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._opts = dataclasses.replace(realtime_model._opts)  # a voice change is per session
        self._instructions: str | None = None
        self._tools = llm.ToolContext.empty()
        self._chat_ctx = llm.ChatContext.empty()

        self._session_id: str | None = None
        self._retries = 0
        self._out = utils.aio.Chan[dict[str, Any] | bytes]()
        self._ready = False
        self._closing = asyncio.Event()
        self._update_lock = asyncio.Lock()
        self._updated: deque[asyncio.Future[dict[str, Any]]] = deque()
        self._expected: dict[str, deque[asyncio.Future[dict[str, Any]]]] = {}

        self._runs: dict[str, _Run] = {}
        self._audio_refs: deque[str] = deque()  # run of each binary frame announced
        self._reply_futures: dict[str, asyncio.Future[llm.GenerationCreatedEvent]] = {}
        self._calls: dict[str, str] = {}  # MOSS call id -> its run, until its result goes out
        # each open delegation's call, as handed to the framework: ctx.update() marks it
        self._delegations: dict[str, llm.FunctionCall] = {}
        self._outputs: set[str] = set()  # tool outputs already handled, by item id
        self._user_speaking = False  # what the framework was told
        self._turn_items: dict[str, str] = {}
        # usage is billed per connection: when this one attached, and whether its usage went out
        self._connections = 0
        self._connection_ref = "-"
        self._counts: Counter[str] = Counter()
        self._snapshot: ConnectionSnapshot | None = None
        self._observers: set[Callable[[ConnectionSnapshot], None]] = set()
        self._usage_reported = False

        self._resampler: rtc.AudioResampler | None = None
        self._resampler_rate = 0
        self._bstream = utils.audio.AudioByteStream(INPUT_RATE, 1, _INPUT_FRAME_SAMPLES)

        self._main_task = asyncio.create_task(self._main(), name="moss.RealtimeSession._main")

    # ------------------------------------------------------------------ public API

    def observe_connections(
        self, callback: Callable[[ConnectionSnapshot], None]
    ) -> Callable[[], None]:
        """Synchronously replay the current attachment, then notify on attach, standby,
        resume and stop. Call the returned function to unsubscribe.
        """

        def notify(snapshot: ConnectionSnapshot) -> None:
            try:
                callback(snapshot)
            except Exception:
                logger.exception("MOSS connection observer failed")

        self._observers.add(notify)
        if self._snapshot is not None:
            notify(self._snapshot)
        return lambda: self._observers.discard(notify)

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    async def update_instructions(self, instructions: str) -> None:
        self._instructions = instructions
        await self._configure({"instructions": instructions})

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        self._tools = llm.ToolContext(tools)
        await self._configure({"tools": self._tool_schemas()})

    def update_options(
        self,
        *,
        tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN,
        voice: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        if is_given(voice) and voice != self._opts.voice:
            self._opts.voice = voice
            if self._ready:
                self._send({"action": "change_voice", "voice_name": voice})

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        diff = llm.utils.compute_chat_ctx_diff(self._chat_ctx, chat_ctx)
        created = [chat_ctx.get_by_id(item_id) for _, item_id in diff.to_create]
        self._chat_ctx = chat_ctx.copy()

        replies: list[str] = []
        for item in created:
            if item is None or item.type != "function_call_output":
                continue  # MOSS keeps its own conversation; only tool results go back
            # a sync of the whole agent context can bring an output back that went out before
            if item.id in self._outputs:
                continue
            self._outputs.add(item.id)
            match = _TOOL_SUFFIX.match(item.call_id)
            base = match["base"] if match else item.call_id
            if base in self._delegations:
                self._report_delegation(base, item, final=bool(match and match["final"]))
            elif item.call_id in self._calls:
                await self._send_tool_result(item)
                if item.reply_required:
                    replies.append(item.call_id)
            else:
                self._trace("output.ignored", ref=_ref(base))

        if replies:
            self._send({"action": "response.create", "response": {"call_ids": replies}})
            for run_id in {self._calls.pop(call_id) for call_id in replies}:
                if (run := self._runs.get(run_id)) is not None:
                    self._release(run)

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if not self._ready:
            return
        if frame.num_channels != 1:
            frame = _to_mono(frame)
        if frame.sample_rate != INPUT_RATE:
            if self._resampler is None or self._resampler_rate != frame.sample_rate:
                self._resampler = rtc.AudioResampler(frame.sample_rate, INPUT_RATE, num_channels=1)
                self._resampler_rate = frame.sample_rate
            frames = self._resampler.push(frame)
        else:
            frames = [frame]
        for resampled in frames:
            for chunk in self._bstream.write(resampled.data.tobytes()):
                self._out.send_nowait(chunk.data.tobytes())

    def push_video(self, frame: rtc.VideoFrame) -> None:
        pass

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        event_id = f"reply_{uuid.uuid4().hex}"
        future = asyncio.get_running_loop().create_future()
        self._reply_futures[event_id] = future
        text = instructions if is_given(instructions) and instructions else "接着和用户说话。"
        self._send(
            {"action": "response.create", "event_id": event_id, "response": {"instructions": text}}
        )

        def _timeout() -> None:
            if not future.done():
                self._reply_futures.pop(event_id, None)
                future.set_exception(llm.RealtimeError("MOSS did not start the requested reply"))

        handle = asyncio.get_running_loop().call_later(_REPLY_TIMEOUT, _timeout)
        future.add_done_callback(lambda _: handle.cancel())
        return future

    def commit_audio(self) -> None:
        pass  # MOSS detects the end of the user's turn itself

    def clear_audio(self) -> None:
        pass

    def interrupt(self) -> None:
        if any(not run.stopped for run in self._runs.values()):
            self._send({"action": "response.cancel"})

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        pass  # the server tracks playback itself (playback=server)

    async def aclose(self) -> None:
        if not self._closing.is_set():
            self._closing.set()
            if self._snapshot is None:
                self._main_task.cancel()  # connecting or in retry backoff
        await asyncio.wait([self._main_task])
        self._out.close()
        for run in list(self._runs.values()):
            self._end_run(run)

    # ------------------------------------------------------------------ session config

    def _tool_schemas(self) -> list[dict[str, Any]]:
        schemas = self._tools.parse_function_tools("openai.responses", strict=False)
        return [s for s in schemas if s.get("name") != self._opts.delegate_tool]

    def _session_config(self) -> dict[str, Any]:
        session: dict[str, Any] = {"tools": self._tool_schemas()}
        if self._opts.persona is not None:
            session["persona"] = self._opts.persona
        if self._instructions is not None:
            session["instructions"] = self._instructions
        if self._opts.reply_language is not None:
            session["reply_language"] = self._opts.reply_language
        if self._opts.scenario is not None:
            session["scenario"] = self._opts.scenario
        return session

    async def _configure(self, session: dict[str, Any]) -> None:
        if not self._ready:
            return  # the handshake sends the whole configuration
        async with self._update_lock:
            future = asyncio.get_running_loop().create_future()
            self._updated.append(future)
            self._send({"action": "session.update", "session": session})
            try:
                data = await asyncio.wait_for(future, _HANDSHAKE_TIMEOUT)
            except asyncio.TimeoutError as e:
                raise llm.RealtimeError("MOSS did not confirm session.update") from e
            if data.get("error"):
                raise llm.RealtimeError(f"MOSS rejected session.update: {data['error']}")

    # ------------------------------------------------------------------ connection

    def _trace(self, stage: str, **fields: object) -> None:
        # Only protocol metadata. In particular, never log packets, arguments or tool outputs.
        logger.info(
            "moss.%s conn=%s %s",
            stage,
            self._connection_ref,
            " ".join(f"{k}={v}" for k, v in fields.items()),
        )

    def _send(self, message: dict[str, Any]) -> None:
        if not self._out.closed:
            self._out.send_nowait(message)

    def _expect(self, action: str) -> asyncio.Future[dict[str, Any]]:
        future = asyncio.get_running_loop().create_future()
        self._expected.setdefault(action, deque()).append(future)
        return future

    async def _main(self) -> None:
        while not self._closing.is_set():
            try:
                await self._connection(reconnecting=self._session_id is not None)
            except Exception as e:
                if self._closing.is_set():
                    break
                retries = self._retries
                if retries >= self._opts.conn_options.max_retry:
                    logger.error("MOSS connection failed: %s", type(e).__name__)
                    self.emit(
                        "error",
                        llm.RealtimeModelError(
                            timestamp=time.time(),
                            label=self._realtime_model.label,
                            error=APIConnectionError(f"MOSS connection failed: {e}"),
                            recoverable=False,
                        ),
                    )
                    break
                delay = self._opts.conn_options._interval_for_retry(retries)
                self._retries += 1
                logger.warning(
                    "MOSS connection lost, reconnecting in %.1fs: %s", delay, type(e).__name__
                )
                await asyncio.sleep(delay)

    async def _connection(self, *, reconnecting: bool) -> None:
        """One WebSocket connection, from attach to its close."""
        self._connection_ref = "-"
        self._counts.clear()
        self._trace(
            "connect", reconnecting=reconnecting, client=self._opts.delegate_tool is not None
        )
        url = f"{self._opts.base_url}?model={self._opts.model}"
        headers = {"Authorization": f"Bearer {self._opts.api_key}"}
        started = time.perf_counter()
        session = utils.http_context.http_session()
        ws = await asyncio.wait_for(
            session.ws_connect(url, headers=headers, heartbeat=20, max_msg_size=16 * 1024 * 1024),
            self._opts.conn_options.timeout,
        )
        read_task = asyncio.create_task(self._read(ws), name="moss.read")
        shutdown = asyncio.create_task(self._closing.wait(), name="moss.shutdown")
        handshake = asyncio.create_task(self._handshake(ws), name="moss.handshake")
        tasks: list[asyncio.Task[Any]] = [read_task, shutdown, handshake]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if read_task in done:
                read_task.result()
                raise APIConnectionError("MOSS closed during handshake")
            if shutdown in done:
                if self._snapshot is not None:
                    await utils.aio.cancel_and_wait(handshake)
                    await self._close_connection(ws, read_task)
                return
            handshake.result()
            tasks.remove(handshake)
            self._retries = 0
            self._trace("ready")
            if not reconnecting:
                self._report_connection_acquired(time.perf_counter() - started)
            else:
                self.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
            self._ready = True
            recycle = asyncio.create_task(self._recycle(), name="moss.recycle")
            writer = asyncio.create_task(self._write(ws), name="moss.write")
            tasks += [writer, recycle]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if read_task in done:
                read_task.result()  # raises what ended the read
                raise APIConnectionError("MOSS closed the connection")
            if writer in done:
                writer.result()
                raise APIConnectionError("MOSS writer stopped")
            self._ready = False
            await utils.aio.cancel_and_wait(writer)
            await self._close_connection(ws, read_task)
        finally:
            self._ready = False
            self._report_usage(None)
            await utils.aio.cancel_and_wait(*tasks)
            await ws.close()
            self._trace(
                "closed",
                code=ws.close_code,
                received=self._counts["session.delegation.created"],
                emitted=self._counts["emitted"],
                pending=len(self._delegations),
                errors=self._counts["error"] + self._counts["handler_error"],
                events=json.dumps(self._counts, separators=(",", ":")),
            )
            self._snapshot = None
            # what was waiting for this connection will not hear back
            for future in [*self._updated, *(f for q in self._expected.values() for f in q)]:
                if not future.done():
                    future.set_exception(APIConnectionError("MOSS connection closed"))
            self._updated.clear()
            self._expected.clear()
            for run in list(self._runs.values()):
                self._end_run(run)
            self._audio_refs.clear()

    async def _handshake(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async def send(message: dict[str, Any]) -> None:
            await ws.send_str(json.dumps(message, ensure_ascii=False))

        async def request(message: dict[str, Any], answer: str) -> dict[str, Any]:
            future = self._expect(answer)
            await send(message)
            return await asyncio.wait_for(future, _HANDSHAKE_TIMEOUT)

        attach: dict[str, Any] = {"action": "attach_session", "session_id": self._session_id}
        if self._opts.delegate_tool is not None:
            attach["delegation"] = {"type": "client"}
        attached = await request(attach, "session_attached")
        self._trace("attached", client=attached.get("delegation") == "client")
        if self._opts.delegate_tool is not None and attached.get("delegation") != "client":
            logger.warning("MOSS did not grant client delegation")

        updated = asyncio.get_running_loop().create_future()
        self._updated.append(updated)
        config = self._session_config()
        self._trace(
            "configure",
            advertised=len(config["tools"]),
            delegate=self._opts.delegate_tool in self._tools.function_tools,
        )
        await send({"action": "session.update", "session": config})
        data = await asyncio.wait_for(updated, _HANDSHAKE_TIMEOUT)
        if data.get("error"):
            raise llm.RealtimeError(f"MOSS rejected the session configuration: {data['error']}")

        configured = await request(
            {"action": "media.configure", "playback": "server"}, "media.configured"
        )
        if configured.get("error"):
            raise llm.RealtimeError(f"MOSS rejected media.configure: {configured['error']}")
        if self._opts.delivery_lead_ms is not None:
            lead = {
                "action": "media.output.configure",
                "delivery_lead_ms": self._opts.delivery_lead_ms,
            }
            await request(lead, "media.output.configured")
        if self._opts.voice:
            await send({"action": "change_voice", "voice_name": self._opts.voice})
        await send({"action": "mic_state", "enabled": True})

    async def _write(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for message in self._out:
            if isinstance(message, bytes):
                await ws.send_bytes(message)
            else:
                await ws.send_str(json.dumps(message, ensure_ascii=False))
                if "delegation_id" in message:
                    self._trace(
                        "sent",
                        action=message["action"],
                        ref=_ref(message["delegation_id"]),
                        status=message.get("status", "-"),
                    )

    async def _recycle(self) -> None:
        """End the connection before MOSS's 60-minute limit, between replies; _main reattaches."""
        await asyncio.sleep(_MAX_CONNECTION_SECONDS)
        while self._runs or self._user_speaking:
            await asyncio.sleep(0.5)
        logger.debug("recycling the MOSS connection")

    async def _close_connection(
        self, ws: aiohttp.ClientWebSocketResponse, reader: asyncio.Task[None]
    ) -> None:
        # Shutdown and recycle share this one path. Never queue a close for the next socket.
        if reader.done() or self._usage_reported:
            return

        async def close() -> None:
            await ws.send_json({"action": "session.close"})
            await reader  # returns on session.closed or disconnect

        self._stop_clock()
        try:
            await asyncio.wait_for(close(), _CLOSE_TIMEOUT)
        except asyncio.TimeoutError:
            pass  # _connection reports an estimate at the frozen stop time

    async def _read(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        while True:
            msg = await ws.receive()
            if msg.type == aiohttp.WSMsgType.BINARY:
                self._on_audio(msg.data)
            elif msg.type == aiohttp.WSMsgType.TEXT:
                event = json.loads(msg.data)
                action = event.get("action", "")
                # Count on receipt, before dispatch. Never print a frame or transcript delta.
                label = (
                    action
                    if isinstance(action, str) and _PROTOCOL_ACTION.fullmatch(action)
                    else "unknown"
                )
                if (
                    len(self._counts) >= 64
                    and label not in self._counts
                    and label not in ("session.delegation.created", "error")
                ):
                    label = "other"
                self._counts[label] += 1
                try:
                    self._on_event(action, event.get("data") or {})
                    if action == "session.closed":
                        return
                except Exception as exc:
                    self._counts["handler_error"] += 1
                    logger.error(
                        "moss.handler_error conn=%s action=%s error=%s",
                        self._connection_ref,
                        label,
                        type(exc).__name__,
                    )
            elif msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSING,
            ):
                return
            elif msg.type == aiohttp.WSMsgType.ERROR:
                raise APIConnectionError(f"MOSS WebSocket error: {ws.exception()}")

    def _publish(self, snapshot: ConnectionSnapshot) -> None:
        self._snapshot = snapshot
        for notify in tuple(self._observers):
            notify(snapshot)

    def _stop_clock(self) -> None:
        if self._snapshot is not None and self._snapshot.stopped_at is None:
            self._publish(dataclasses.replace(self._snapshot, stopped_at=time.monotonic()))

    def _report_usage(self, usage: Any) -> None:
        """Report one connection's usage once: MOSS's final receipt (``session.closed``), or,
        when the connection ended without one, how long it lasted, marked as estimated."""
        if self._snapshot is None or self._usage_reported:
            return
        self._stop_clock()
        assert self._snapshot.stopped_at is not None
        duration = self._snapshot.stopped_at - self._snapshot.started_at
        receipt = _receipt(usage)
        if receipt is None:
            logger.warning("MOSS sent no usage for this connection; reporting its length instead")
        # Build the metrics before marking the connection reported, so a failure leaves the estimate.
        metrics = RealtimeModelMetrics(
            label=self._realtime_model.label,
            request_id=self._snapshot.request_id,
            timestamp=self._snapshot.timestamp,
            duration=duration,
            **(receipt or {"session_duration": duration}),
            estimated=receipt is None,
            input_token_details=RealtimeModelMetrics.InputTokenDetails(),
            output_token_details=RealtimeModelMetrics.OutputTokenDetails(),
            metadata=Metadata(
                model_name=self._realtime_model.model,
                model_provider=self._realtime_model.provider,
            ),
        )
        self._usage_reported = True
        if receipt is not None:
            self._publish(dataclasses.replace(self._snapshot, reported=frozenset(receipt)))
        self.emit("metrics_collected", metrics)

    # ------------------------------------------------------------------ server events

    def _on_event(self, action: str, data: dict[str, Any]) -> None:
        if (waiting := self._expected.get(action)) and not (future := waiting.popleft()).done():
            future.set_result(data)
        if action == "session_attached" and self._snapshot is None:
            self._session_id = data.get("session_id") or self._session_id
            self._connections += 1
            self._usage_reported = False
            self._connection_ref = _ref(f"{self._session_id}#{self._connections}")
            self._publish(
                ConnectionSnapshot(
                    f"{self._session_id}#{self._connections}", time.time(), time.monotonic()
                )
            )
        elif action in ("session.paused", "session.resumed"):
            current = self._snapshot
            if current is None or current.stopped_at is not None:
                return
            if action == "session.paused" and current.paused_at is None:
                self._publish(dataclasses.replace(current, paused_at=time.monotonic()))
            elif action == "session.resumed" and current.paused_at is not None:
                elapsed = time.monotonic() - current.paused_at
                if isinstance(data.get("paused_ms"), (int, float)):
                    elapsed = data["paused_ms"] / 1000
                self._publish(
                    dataclasses.replace(
                        current, paused_at=None, paused_seconds=current.paused_seconds + elapsed
                    )
                )
        elif action == "session.updated":
            self._trace("configured", accepted=not data.get("error"))
            if self._updated and not (future := self._updated.popleft()).done():
                future.set_result(data)
        elif action == "session.closed":
            self._report_usage(data.get("usage"))
        elif action == "input.speech.started":
            # while a reply runs, MOSS decides whether this is an interruption (response.audio.stop)
            if not any(not run.stopped for run in self._runs.values()):
                self._user_started()
        elif action == "input.speech.stopped":
            if self._user_speaking:
                self._user_speaking = False
                self.emit(
                    "input_speech_stopped",
                    llm.InputSpeechStoppedEvent(user_transcription_enabled=True),
                )
        elif action in (
            "input.transcript.updated",
            "input.transcript.done",
            "input.transcript.revised",
        ):
            self._on_input_transcript(action, data)
        elif action == "response.created":
            self._on_response_created(data)
        elif action == "response.audio.context":
            self._audio_refs.append(data.get("run_id", ""))
        elif action == "output.transcript.updated":
            if (run := self._runs.get(data.get("run_id", ""))) is not None:
                self._on_output_text(run, data.get("text", ""))
        elif action == "output.transcript.done":
            self._trace(action, run=_ref(data.get("run_id")))
            if (run := self._runs.get(data.get("run_id", ""))) is not None:
                self._on_output_text(run, data.get("text", ""))
                if run.generation is not None and not run.held:
                    run.generation.message.text_ch.close()
        elif action == "response.audio.done":
            if (
                run := self._runs.get(data.get("run_id", ""))
            ) is not None and run.generation is not None:
                if not run.held:
                    run.generation.message.audio_ch.close()
        elif action == "response.audio.stop":
            if (run := self._runs.get(data.get("run_id", ""))) is not None:
                run.stopped = True
                run.pending.clear()
                if data.get("reason") == "barge-in":
                    self._user_started()  # the framework interrupts the speech and its buffered audio
                if run.generation is not None:
                    run.generation.message.audio_ch.close()
        elif action == "response.function_call_arguments.done":
            self._on_function_call(data)
        elif action == "response.done":
            response = data.get("response") or {}
            for output in response.get("output") or []:
                if output.get("type") == "function_call":
                    self._on_function_call({**output, "response_id": response.get("id")})
            if (run := self._runs.get(response.get("id", ""))) is not None and run.call_ids:
                self._hold(run)
        elif action in ("response.ended", "response.interrupted"):
            self._trace(
                action,
                run=_ref(data.get("run_id")),
                received=self._counts["session.delegation.created"],
            )
            if (run := self._runs.get(data.get("run_id", ""))) is not None:
                self._end_run(run)
        elif action == "session.delegation.created":
            self._on_delegation(data)
        elif action == "session.delegation.cancelled":
            ref = data.get("delegation_id", "")
            self._trace("delegation.cancelled", ref=_ref(ref), pending=ref in self._delegations)
            self._delegations.pop(ref, None)
        elif action.startswith("session.delegation.") and _PROTOCOL_ACTION.fullmatch(action):
            self._trace("delegation.unhandled", action=action, ref=_ref(data.get("delegation_id")))
        elif action == "error":
            error = data.get("error") or data
            code = str(error.get("code"))
            logger.warning(
                "moss.error conn=%s code=%s",
                self._connection_ref,
                code if re.fullmatch(r"[\w.-]{1,64}", code, re.ASCII) else "unknown",
            )

    def _user_started(self) -> None:
        if not self._user_speaking:
            self._user_speaking = True
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())

    def _on_input_transcript(self, action: str, data: dict[str, Any]) -> None:
        turn = str(data.get("turn", ""))
        if action != "input.transcript.updated":
            self._trace(action, turn=_ref(turn))
        item_id = self._turn_items.setdefault(turn, utils.shortuuid("item_moss_user_"))
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=item_id,
                transcript=data.get("text", ""),
                is_final=action != "input.transcript.updated",
            ),
        )

    def _on_response_created(self, data: dict[str, Any]) -> None:
        run = _Run(run_id=data.get("run_id", ""))
        self._trace(
            "response.created", run=_ref(run.run_id), turn=_ref(str(data.get("turn_id", "")))
        )
        self._runs[run.run_id] = run
        future = self._reply_futures.pop(data.get("client_event_id", ""), None)
        if future is None and data.get("client_event_id") is None and self._reply_futures:
            # a reply MOSS starts on its own may also be the one asked for; claim the oldest
            future = self._reply_futures.pop(next(iter(self._reply_futures)))
        self._open_generation(run, user_initiated=future is not None, future=future)

    def _open_generation(
        self,
        run: _Run,
        *,
        user_initiated: bool = False,
        future: asyncio.Future[llm.GenerationCreatedEvent] | None = None,
    ) -> _Generation:
        run.parts += 1
        message_id = run.run_id if run.parts == 1 else f"{run.run_id}_{run.parts}"
        modalities: asyncio.Future[list[Literal["text", "audio"]]] = asyncio.Future()
        modalities.set_result(["audio", "text"])
        text_ch = utils.aio.Chan[str]()
        audio_ch = utils.aio.Chan[rtc.AudioFrame]()
        message = llm.MessageGeneration(
            message_id=message_id, text_stream=text_ch, audio_stream=audio_ch, modalities=modalities
        )
        generation = _Generation(
            message_ch=utils.aio.Chan(),
            function_ch=utils.aio.Chan(),
            message=_Message(message=message, text_ch=text_ch, audio_ch=audio_ch),
        )
        generation.message_ch.send_nowait(message)
        run.generation = generation
        event = llm.GenerationCreatedEvent(
            message_stream=generation.message_ch,
            function_stream=generation.function_ch,
            user_initiated=user_initiated,
            response_id=run.run_id,
        )
        if future is not None and not future.done():
            future.set_result(event)
        self.emit("generation_created", event)
        return generation

    def _on_audio(self, data: bytes) -> None:
        run_id = self._audio_refs.popleft() if self._audio_refs else ""
        run = self._runs.get(run_id)
        if run is None or run.stopped or not data:
            return
        frame = rtc.AudioFrame(
            data=data, sample_rate=OUTPUT_RATE, num_channels=1, samples_per_channel=len(data) // 2
        )
        self._route(run, frame)

    def _on_output_text(self, run: _Run, text: str) -> None:
        # each update is the whole transcript of the run so far
        if run.stopped or len(text) <= run.text_sent:
            return
        delta = text[run.text_sent :]
        run.text_sent = len(text)
        self._route(run, delta)

    def _route(self, run: _Run, chunk: rtc.AudioFrame | str) -> None:
        if run.held:
            run.pending.append(chunk)
            return
        generation = run.generation or self._open_generation(run)
        ch = generation.message.text_ch if isinstance(chunk, str) else generation.message.audio_ch
        if not ch.closed:
            ch.send_nowait(chunk)  # type: ignore[arg-type]

    def _on_function_call(self, data: dict[str, Any]) -> None:
        call_id = data.get("call_id")
        run = self._runs.get(data.get("response_id", ""))
        name = data.get("name")
        self._trace(
            "function",
            run=_ref(data.get("response_id")),
            ref=_ref(call_id),
            tool=name
            if isinstance(name, str) and self._tools.get_function_tool(name)
            else "unknown",
            duplicate=bool(run and call_id in run.call_ids),
            held=bool(run and run.held),
        )
        if not call_id or run is None or call_id in run.call_ids or run.held:
            return
        run.call_ids.add(call_id)
        self._calls[call_id] = run.run_id
        generation = run.generation or self._open_generation(run)
        generation.function_ch.send_nowait(
            llm.FunctionCall(
                call_id=call_id, name=data.get("name", ""), arguments=data.get("arguments") or "{}"
            )
        )

    def _hold(self, run: _Run) -> None:
        """The run waits for its tool results: end its generation so the framework runs the tools."""
        run.held = True
        if run.generation is not None:
            run.generation.close()
            run.generation = None

    def _release(self, run: _Run) -> None:
        """Tool results went out: the rest of the run plays as a generation of its own."""
        run.held = False
        pending, run.pending = run.pending, []
        for chunk in pending:
            self._route(run, chunk)

    def _end_run(self, run: _Run) -> None:
        if run.generation is not None:
            run.generation.close()
        self._runs.pop(run.run_id, None)
        for call_id in run.call_ids:
            self._calls.pop(call_id, None)

    async def _send_tool_result(self, item: llm.FunctionCallOutput) -> None:
        created = self._expect("conversation.item.created")
        self._send(
            {
                "action": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": item.output,
                },
            }
        )
        try:
            await asyncio.wait_for(created, _HANDSHAKE_TIMEOUT)
        except (asyncio.TimeoutError, APIConnectionError):
            logger.warning("MOSS did not confirm tool result ref=%s", _ref(item.call_id))
        else:
            self._trace("function.result", ref=_ref(item.call_id), error=item.is_error)

    # ------------------------------------------------------------------ delegation

    def _on_delegation(self, data: dict[str, Any]) -> None:
        delegation = data.get("delegation") if isinstance(data, dict) else None
        delegation_id = delegation.get("id") if isinstance(delegation, dict) else None
        ref = _ref(delegation_id)
        self._trace(
            "delegation.received",
            ref=ref,
            objective=bool(isinstance(data, dict) and data.get("objective")),
        )
        name = self._opts.delegate_tool
        if not isinstance(delegation_id, str) or not delegation_id or name is None:
            self._trace(
                "delegation.ignored", ref=ref, reason="disabled" if name is None else "invalid_id"
            )
            return
        tool = next(
            (
                t
                for t in self._tools.parse_function_tools("openai.responses", strict=False)
                if t.get("name") == name
            ),
            None,
        )
        param = _task_parameter(tool) if tool is not None else None
        if param is None:
            self._trace(
                "delegation.rejected",
                ref=ref,
                reason="missing_tool" if tool is None else "invalid_schema",
            )
            logger.error("cannot delegate: no compatible tool ref=%s", ref)
            self._send({"action": "session.delegation.cancel", "delegation_id": delegation_id})
            return
        task = data.get("objective") or ""
        context = [
            f"{'用户' if c.get('role') == 'user' else '助手'}：{c.get('content', '')}"
            for c in data.get("context") or []
        ]
        if context:
            task += "\n\n对话里的相关内容：\n" + "\n".join(context)
        # a generation with nothing to say and one call: the framework runs the tool
        message_ch = utils.aio.Chan[llm.MessageGeneration]()
        function_ch = utils.aio.Chan[llm.FunctionCall]()
        arguments = json.dumps({param: task}, ensure_ascii=False)
        call = llm.FunctionCall(call_id=delegation_id, name=name, arguments=arguments)
        self._delegations[delegation_id] = call
        function_ch.send_nowait(call)
        message_ch.close()
        function_ch.close()
        self.emit(
            "generation_created",
            llm.GenerationCreatedEvent(
                message_stream=message_ch,
                function_stream=function_ch,
                user_initiated=False,
                response_id=delegation_id,
            ),
        )
        self._counts["emitted"] += 1
        self._trace("delegation.emitted", ref=ref)

    def _report_delegation(
        self, delegation_id: str, item: llm.FunctionCallOutput, *, final: bool
    ) -> None:
        if not final:
            # without ctx.update() first, the tool's only output is its result
            call = self._delegations[delegation_id]
            final = item.call_id == delegation_id and not call.extra.get(_NON_BLOCKING)
        content = _clip(item.output)
        self._trace(
            "delegation.output",
            ref=_ref(delegation_id),
            final=final,
            error=item.is_error,
            reply=item.reply_required,
            empty=not content,
        )
        if not final:
            kind = "commentary" if item.reply_required else "thinking"
            self._append(kind, delegation_id, content, "in_progress")
            return
        del self._delegations[delegation_id]
        if item.is_error:
            self._append("commentary", delegation_id, content or "任务失败了", "failed")
        elif item.reply_required:
            self._append("commentary", delegation_id, content, "completed")
        else:
            self._send({"action": "session.delegation.cancel", "delegation_id": delegation_id})

    def _append(self, kind: str, delegation_id: str, content: str, status: str) -> None:
        if not content:
            return
        self._send(
            {
                "action": f"session.{kind}.append",
                "event_id": uuid.uuid4().hex,
                "delegation_id": delegation_id,
                "content": content,
                "status": status,
            }
        )


def _receipt(usage: Any) -> dict[str, Any] | None:
    """The fields of RealtimeModelMetrics that a session.closed usage receipt reports, or None
    without a valid audio duration. A field MOSS left out or sent malformed stays out: unknown.
    """
    if not isinstance(usage, dict):
        return None

    def number(name: str) -> float | None:
        value = usage.get(name)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and 0 <= value < math.inf
        ):
            return value
        if value is not None:
            logger.warning("MOSS usage has an invalid %s", name)
        return None

    audio = number("audio_duration_ms")
    if audio is None:
        return None
    fields: dict[str, Any] = {"session_duration": audio / 1000}
    if (video := number("video_duration_ms")) is not None:
        fields["video_duration"] = video / 1000
    if (searches := number("web_search_count")) is not None and float(searches).is_integer():
        fields["web_search_count"] = int(searches)
    return fields


def _task_parameter(tool: dict[str, Any]) -> str | None:
    """The one string argument of the delegate tool."""
    properties = (tool.get("parameters") or {}).get("properties") or {}
    strings = [name for name, schema in properties.items() if schema.get("type") == "string"]
    return strings[0] if len(strings) == 1 else None


def _clip(text: str) -> str:
    text = text.strip()
    return text if len(text) <= _MAX_APPEND_CHARS else text[: _MAX_APPEND_CHARS - 1] + "…"


def _to_mono(frame: rtc.AudioFrame) -> rtc.AudioFrame:
    import numpy as np

    samples = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
    mono = samples.mean(axis=1).astype(np.int16)
    return rtc.AudioFrame(
        data=mono.tobytes(),
        sample_rate=frame.sample_rate,
        num_channels=1,
        samples_per_channel=frame.samples_per_channel,
    )
