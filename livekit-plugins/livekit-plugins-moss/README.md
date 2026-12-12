# livekit-plugins-moss

MOSS-Live 实时语音模型（`/v1/realtime`）的 LiveKit Agents 插件。模型自己听、想、说：轮次判断、打断、转写和语音都由 MOSS 完成，工具在 LiveKit 的 Agent 里执行。

## 使用

```python
from livekit.agents import AgentSession
from livekit.plugins import moss

session = AgentSession(
    llm=moss.RealtimeModel(persona={"name": "豆豆", "prompt": "你是一个桌面语音助手。"}),
)
```

API key 默认读环境变量 `MOSS_API_KEY`。

## 后台委派

传 `delegate_tool` 后，会话以 client 委派模式连接：MOSS 自己判断哪些事交给后台，发来 `session.delegation.created`，插件就调用 Agent 里这个名字的工具。这个工具只接一个字符串参数（任务描述），按异步工具的方式汇报：

| 工具里的动作 | 发给 MOSS |
| --- | --- |
| `await ctx.update(msg, silent=True)` | `session.thinking.append`：模型知道，不说 |
| `await ctx.update(msg)` | `session.commentary.append`（in_progress）：模型说给用户听 |
| 返回结果 | `session.commentary.append`（completed）：模型播报结果 |
| 抛出错误 | `session.commentary.append`（failed） |
| 返回 `None` | `session.delegation.cancel`：任务取消，不再播报 |

这个工具不会作为普通工具交给模型。把它放进 `AsyncToolset` 时设 `tool_handling={"async_options": {"update_template": "{message}"}}`，MOSS 收到的就是进度原文，而不是框架给 LLM 包的那层说明。

## 行为说明

- 音频按服务端节奏播放（`playback=server`），不发播放回执；`delivery_lead_ms` 限制服务端提前发送的音频，打断时缓冲更少。
- 用户开口时，如果模型正在回复，插件等 MOSS 判定打断（`response.audio.stop`）才通知框架，附和声不会打断回复。
- 单次连接最长 60 分钟，插件在两次回复之间用同一个 `session_id` 重连。
