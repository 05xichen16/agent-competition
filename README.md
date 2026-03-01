# Agent Competition Agent (Python, v2)

## 说明
- 实现语言：Python
- HTTP 请求库：仅使用 `requests`
- Agent 接口：`POST /api/v1/chat`
- 监听端口：默认 `8191`

## v2 强化能力
- 更稳的条件抽取：模型解析 + 规则补齐（预算、户型、地铁、面积等高频条件）。
- 多轮约束继承：同 `session_id` 下自动继承并合并上一轮筛选条件，支持“清空/去掉条件”。
- 候选打分排序：按预算、面积、地铁距离、通勤时长、装修/朝向/电梯等维度综合打分。
- 平台比价策略：触发“比价/跨平台/哪个便宜”等意图时，自动查询链家/安居客/58同城并按 `house_id` 聚合比较。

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
