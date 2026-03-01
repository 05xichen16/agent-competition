# Agent Competition Baseline (Python)

## 说明
- 实现语言：Python
- HTTP 请求库：仅使用 `requests`
- Agent 接口：`POST /api/v1/chat`
- 监听端口：默认 `8191`

## 占位符配置（按你的要求默认留空）
- 仿真服务地址：`SIM_BASE_URL=http://7.225.29.223:8080`
- 模型请求地址模板：`MODEL_URL_TEMPLATE=http://{model_ip}:8888/v1/chat/completions`
  - 如果需要完全占位，可改成 `__MODEL_URL_TEMPLATE__`

## 环境变量
- `SIM_BASE_URL`：仿真服务基础地址（例如 `http://x.x.x.x:8080`）
- `MODEL_URL_TEMPLATE`：模型转发接口模板（包含 `{model_ip}`）
- `MODEL_NAME`：默认 `qwen3-32b`
- `COMPETITION_USER_ID`：比赛平台注册工号（用于 `X-User-ID`）
- `PORT`：服务端口（默认 `8191`）

## 安装与启动
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## 接口示例
```bash
curl -X POST http://localhost:8191/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model_ip":"127.0.0.1",
    "session_id":"demo-session-1",
    "message":"帮我找海淀两居，预算9000，近地铁"
  }'
```

## 返回规则
- 普通对话：`response` 返回自然语言
- 查询房源：`response` 返回 JSON 字符串，包含：
  - `message`
  - `houses`（房源 ID 数组）
