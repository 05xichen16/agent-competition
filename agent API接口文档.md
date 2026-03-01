# Agent API 接口文档

## 一、说明

选手的 Agent 程序运行在本地，并启动监听端口。  
启动后，需要将监听端口配置到大赛平台的 Agent 配置中。

---

## 二、基础信息

- **Base URL**: `http://localhost:8191`
- **Content-Type**: `application/json`

---

# 三、对话接口

## 1️⃣ 接口地址

```
POST /api/v1/chat
```

---

## 2️⃣ 请求参数

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| model_ip | string | 是 | 模型资源接口 IP（端口固定为 8888） |
| session_id | string | 是 | 会话 ID，多轮用例会使用同一个 session_id，需要自行管理上下文 |
| message | string | 是 | 用户消息 |

---

## 3️⃣ 请求示例

```bash
curl -X POST http://localhost:8191/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model_ip":"xxx.xxx.xx.x",
    "session_id": "abc123",
    "message": "查询海淀区的房源"
  }'
```

---

## 4️⃣ 响应参数

| 字段 | 类型 | 说明 |
|------|------|------|
| session_id | string | 会话ID |
| response | string | Agent 回复内容 |
| status | string | 处理状态 |
| tool_results | array | 工具调用结果 |
| timestamp | int | 时间戳 |
| duration_ms | int | 处理耗时（毫秒） |

---

## 5️⃣ 响应示例

```json
{
  "session_id": "abc123",
  "response": "为您找到海淀区3套房源...",
  "status": "success",
  "tool_results": [
    {
      "name": "bash",
      "success": true,
      "output": "..."
    }
  ],
  "timestamp": 1704067200,
  "duration_ms": 1500
}
```

---

# 四、Agent 输入输出约定

为确保 Agent 能被统一调度，必须严格遵循以下规范。

---

## 1️⃣ 输入格式（POST /api/v1/chat）

```json
{
  "session_id": "会话ID",
  "message": "用户消息"
}
```

---

## 2️⃣ 输出格式

```json
{
  "session_id": "会话ID",
  "response": "Agent回复内容",
  "status": "success",
  "tool_results": [...],
  "timestamp": 1704067200,
  "duration_ms": 1500
}
```

---

# 五、response 字段规则

## 1️⃣ 不同场景返回格式说明

| 场景 | response 内容 | 示例 |
|------|---------------|------|
| 普通对话 | 自然语言文本 | `"您好，请问有什么可以帮您？"` |
| 房源查询完成后 | JSON 字符串（需转义） | `"{\"message\": \"...\", \"houses\": [\"HF_2101\"]}"` |

---

## 2️⃣ 房源查询返回格式（必须遵守）

当完成房源查询后：

- `response` 字段必须是 **合法 JSON 字符串**
- 必须包含以下字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| message | string | 给用户的回复说明 |
| houses | array | 房源 ID 列表 |

---

### 示例（未转义版本，仅示意结构）

```json
{
  "message": "为您找到以下符合条件的房源：",
  "houses": ["HF_4", "HF_6", "HF_277"]
}
```

---

### 实际 response 中必须转义后的格式

```json
"{\"message\":\"为您找到以下符合条件的房源：\",\"houses\":[\"HF_4\",\"HF_6\",\"HF_277\"]}"
```

---

## 3️⃣ 关键规则

- 普通对话：直接输出自然语言文本
- 房源查询完成后：`response` 必须是 JSON 字符串（需转义）
- JSON 字符串必须合法
- 不得包含自然语言前缀

---

# 六、模型调用接口

模型接口 IP 由判题器通过 `model_ip` 字段传入。  
端口固定：`8888`

---

## （V1）转发模型请求

```
POST /v1/chat/completions
```

### 说明

- 用于评测过程中 Agent 调用模型
- 需要传递评测统计信息

### 请求头

| 头部 | 必填 | 说明 |
|------|------|------|
| Session-ID | 是 | 评测会话 ID（由评测接口生成） |

---

## （V2）转发模型请求

```
POST /v2/chat/completions
```

### 说明

- 无需 Session-ID
- 用于调试模型调用
- 不参与评测统计

---

## 请求参数格式

与 OpenAI Chat Completion API 兼容：

```json
{
  "model": "",
  "messages": [
    {
      "role": "user",
      "content": "你好"
    }
  ],
  "tools": [...],
  "stream": false
}
```

---

## 响应格式

与 OpenAI Chat Completion API 兼容：

```json
{
  "id": "chatcmpl-xxx",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "qwen3-30b-a3b-instruct-2507",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "你好！有什么可以帮助你的吗？"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 20,
    "total_tokens": 30
  }
}
```

---

# 七、实现注意事项

- 必须按 `session_id` 维度管理上下文
- 严格区分普通对话与房源查询完成态
- 房源查询完成后，`response` 必须是合法且已转义的 JSON 字符串
- 模型 token 消耗会影响最终排名，应合理控制调用次数与提示词长度

---