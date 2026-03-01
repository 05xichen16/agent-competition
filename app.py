import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import requests
from flask import Flask, jsonify, request


SIM_BASE_URL = os.getenv("SIM_BASE_URL", "http://7.225.29.223:8080")
MODEL_URL_TEMPLATE = os.getenv(
    "MODEL_URL_TEMPLATE",
    "http://{model_ip}:8888/v1/chat/completions",
)
MODEL_NAME = os.getenv("MODEL_NAME", "qwen3-32b")
COMPETITION_USER_ID = os.getenv("COMPETITION_USER_ID", "__YOUR_EMPLOYEE_ID__")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "15"))


@dataclass
class SessionState:
    # 每个评测会话独立维护状态：是否已初始化 + 简短对话历史。
    initialized: bool = False
    history: List[Dict[str, str]] = field(default_factory=list)


SESSION_STORE: Dict[str, SessionState] = {}


class SimApiClient:
    # 仿真服务接口封装。所有 HTTP 调用都通过 requests 实现。
    def __init__(self, base_url: str, user_id: str, timeout: float = 15) -> None:
        self.base_url = base_url.rstrip("/")
        self.user_id = user_id
        self.timeout = timeout
        self.http = requests.Session()

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        need_user_id: bool = True,
    ) -> Dict[str, Any]:
        headers = {}
        if need_user_id:
            headers["X-User-ID"] = self.user_id
        resp = self.http.request(
            method=method,
            url=self._url(path),
            params=params,
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def init_houses(self) -> Dict[str, Any]:
        return self._request("POST", "/api/houses/init", params=None, need_user_id=True)

    def search_houses(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        return self._request(
            "GET",
            "/api/houses/by_platform",
            params=filters,
            need_user_id=True,
        )

    def houses_nearby(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("GET", "/api/houses/nearby", params=params, need_user_id=True)

    def nearby_landmarks(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return self._request(
            "GET",
            "/api/houses/nearby_landmarks",
            params=params,
            need_user_id=True,
        )

    def search_landmark(self, q: str) -> Dict[str, Any]:
        return self._request(
            "GET",
            "/api/landmarks/search",
            params={"q": q},
            need_user_id=False,
        )

    def house_action(self, house_id: str, action: str, listing_platform: str) -> Dict[str, Any]:
        path = f"/api/houses/{house_id}/{action}"
        return self._request(
            "POST",
            path,
            params={"listing_platform": listing_platform},
            need_user_id=True,
        )


class ModelClient:
    # 最小化模型转发客户端，兼容比赛模型接口格式。
    def __init__(self, url_template: str, model_name: str, timeout: float = 15) -> None:
        self.url_template = url_template
        self.model_name = model_name
        self.timeout = timeout
        self.http = requests.Session()

    def chat(
        self,
        model_ip: str,
        session_id: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> Optional[str]:
        if not model_ip:
            return None
        if "__" in self.url_template:
            return None
        url = self.url_template.format(model_ip=model_ip)
        headers = {"Content-Type": "application/json", "Session-ID": session_id}
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        try:
            resp = self.http.post(url, headers=headers, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception:
            return None


def _extract_first_json(text: str) -> Optional[Dict[str, Any]]:
    # 模型输出可能夹杂额外文本，这里尝试提取最外层 JSON 对象作为解析结果。
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    block = text[start : end + 1]
    try:
        return json.loads(block)
    except Exception:
        return None


def parse_intent_with_model(
    model_client: ModelClient,
    model_ip: str,
    session_id: str,
    message: str,
    history: List[Dict[str, str]],
) -> Optional[Dict[str, Any]]:
    # 用模型把自然语言转换为结构化意图对象。
    prompt = (
        "你是租房助手的意图解析器。"
        "请只输出一个JSON对象，不要输出任何多余文本。"
        "字段: intent(chat/search/rent/terminate/offline/nearby_landmarks), "
        "house_id, platform, landmark, community, filters(object), max_distance_m(number)。"
        "filters可包含: district, area, min_price, max_price, bedrooms, rental_type, "
        "decoration, orientation, elevator, min_area, max_area, subway_station, max_subway_dist, "
        "utilities_type, commute_to_xierqi_max, available_from_before, listing_platform。"
        "若无则留空字符串或空对象。"
    )
    # 给意图解析补充最近历史，提升多轮指代与条件继承的稳定性。
    recent_history = []
    for msg in history[-10:]:
        role = msg.get("role")
        content = msg.get("content")
        if role in {"user", "assistant"} and isinstance(content, str):
            recent_history.append({"role": role, "content": content})

    messages = [{"role": "system", "content": prompt}] + recent_history + [{"role": "user", "content": message}]
    content = model_client.chat(model_ip=model_ip, session_id=session_id, messages=messages, temperature=0.0)
    return _extract_first_json(content or "")


def normalize_parsed(parsed: Dict[str, Any]) -> Dict[str, Any]:
    # 归一化解析结果，确保下游处理函数使用固定字段。
    if not isinstance(parsed, dict):
        parsed = {}
    result = {
        "intent": str(parsed.get("intent", "chat") or "chat"),
        "house_id": str(parsed.get("house_id", "") or ""),
        "platform": str(parsed.get("platform", "") or ""),
        "landmark": str(parsed.get("landmark", "") or ""),
        "community": str(parsed.get("community", "") or ""),
        "filters": parsed.get("filters", {}) if isinstance(parsed.get("filters"), dict) else {},
        "max_distance_m": parsed.get("max_distance_m", None),
    }
    if result["platform"] and "listing_platform" not in result["filters"]:
        result["filters"]["listing_platform"] = result["platform"]
    return result


def house_items_from_response(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    # 不同接口返回列表字段位置不一致，这里统一提取。
    block = data.get("data", {})
    if isinstance(block, list):
        return block
    if isinstance(block, dict):
        if isinstance(block.get("items"), list):
            return block["items"]
        if isinstance(block.get("list"), list):
            return block["list"]
    return []


def build_search_response(items: List[Dict[str, Any]], message: str) -> str:
    # 比赛规则：房源查询结果必须返回 JSON 字符串，且包含 message + houses 字段。
    top = items[:5]
    house_ids = []
    for it in top:
        hid = it.get("house_id") or it.get("id")
        if hid:
            house_ids.append(str(hid))
    if not house_ids:
        payload = {"message": "未找到符合条件的房源，请放宽筛选条件后再试。", "houses": []}
    else:
        payload = {"message": f"为您找到 {len(house_ids)} 套候选房源（最多展示5套）。", "houses": house_ids}
    return json.dumps(payload, ensure_ascii=False)


def reply_with_model(model_client: ModelClient, model_ip: str, session_id: str, history: List[Dict[str, str]], user_message: str) -> str:
    # 非工具意图的普通聊天兜底路径。
    sys_prompt = "你是租房Agent，回答简洁、专业。"
    messages = [{"role": "system", "content": sys_prompt}] + history[-10:] + [{"role": "user", "content": user_message}]
    content = model_client.chat(model_ip=model_ip, session_id=session_id, messages=messages, temperature=0.3)
    if content:
        return content.strip()
    return "请告诉我你的预算、区域、户型、是否近地铁等条件，我可以帮你筛选房源。"


app = Flask(__name__)
sim_client = SimApiClient(base_url=SIM_BASE_URL, user_id=COMPETITION_USER_ID, timeout=REQUEST_TIMEOUT)
model_client = ModelClient(url_template=MODEL_URL_TEMPLATE, model_name=MODEL_NAME, timeout=REQUEST_TIMEOUT)


def ensure_session_initialized(state: SessionState, tool_results: List[Dict[str, Any]]) -> None:
    # 每个会话仅初始化一次房源数据，避免重复测试时状态脏数据影响结果。
    if state.initialized or "__" in SIM_BASE_URL:
        return
    try:
        init_ret = sim_client.init_houses()
        tool_results.append({"name": "houses_init", "success": True, "output": init_ret})
        state.initialized = True
    except Exception as e:
        tool_results.append({"name": "houses_init", "success": False, "output": str(e)})


def handle_search_intent(parsed: Dict[str, Any], tool_results: List[Dict[str, Any]]) -> str:
    # 搜索流程：
    # 1) 有地标：先查地标，再走 nearby 房源查询
    # 2) 无地标：直接走 by_platform 通用筛选
    filters = parsed.get("filters", {})
    filters.setdefault("page", 1)
    filters.setdefault("page_size", 50)

    if parsed.get("landmark"):
        landmark_name = parsed["landmark"]
        lm = sim_client.search_landmark(landmark_name)
        tool_results.append({"name": "search_landmark", "success": True, "output": lm})
        lm_items = lm.get("data", {}).get("items", []) if isinstance(lm.get("data"), dict) else []
        if lm_items:
            nearby_params = {
                "landmark_id": lm_items[0].get("id") or landmark_name,
                "max_distance": parsed.get("max_distance_m") or 2000,
                "page": 1,
                "page_size": 50,
            }
            if filters.get("listing_platform"):
                nearby_params["listing_platform"] = filters["listing_platform"]
            ret = sim_client.houses_nearby(nearby_params)
            tool_results.append({"name": "houses_nearby", "success": True, "output": ret})
            items = house_items_from_response(ret)
            return build_search_response(items, "")

    ret = sim_client.search_houses(filters)
    tool_results.append({"name": "houses_search", "success": True, "output": ret})
    items = house_items_from_response(ret)
    return build_search_response(items, "")


def handle_house_action_intent(parsed: Dict[str, Any], intent: str, tool_results: List[Dict[str, Any]]) -> str:
    # 执行 rent/terminate/offline 操作。必须真实调用仿真 API 才算有效操作。
    house_id = parsed.get("house_id")
    platform = parsed.get("platform") or parsed.get("filters", {}).get("listing_platform") or "安居客"
    if not house_id:
        return "请提供房源ID（例如 HF_2001）后我再执行操作。"

    action_map = {"rent": "rent", "terminate": "terminate", "offline": "offline"}
    ret = sim_client.house_action(house_id, action_map[intent], platform)
    tool_results.append(
        {
            "name": f"house_{intent}",
            "success": True,
            "output": ret,
        }
    )
    return f"已完成操作：{intent} {house_id}（平台：{platform}）。"


def handle_nearby_landmarks_intent(
    parsed: Dict[str, Any], user_message: str, tool_results: List[Dict[str, Any]]
) -> str:
    # 查询某小区周边配套（商超/公园）。
    community = parsed.get("community")
    if not community:
        return "请提供小区名，我可以查询周边商超和公园。"

    lm_type = "shopping" if any(k in user_message for k in ["商场", "商超"]) else "park"
    params = {
        "community": community,
        "type": lm_type,
        "max_distance_m": parsed.get("max_distance_m") or 3000,
    }
    ret = sim_client.nearby_landmarks(params)
    tool_results.append({"name": "nearby_landmarks", "success": True, "output": ret})
    items = house_items_from_response(ret)
    if not items:
        return f"未查询到 {community} 附近符合条件的地标。"

    top3 = items[:3]
    names = [str(x.get("name", "")) for x in top3 if x.get("name")]
    return f"{community}附近可参考：{ '、'.join(names) }。"


def dispatch_intent(
    intent: str,
    parsed: Dict[str, Any],
    user_message: str,
    session_id: str,
    state: SessionState,
    model_ip: str,
    tool_results: List[Dict[str, Any]],
) -> str:
    # 意图分发器：让 chat_handler 主流程更薄、更易读。
    if intent == "search":
        return handle_search_intent(parsed, tool_results)
    if intent in {"rent", "terminate", "offline"}:
        return handle_house_action_intent(parsed, intent, tool_results)
    if intent == "nearby_landmarks":
        return handle_nearby_landmarks_intent(parsed, user_message, tool_results)
    return reply_with_model(
        model_client=model_client,
        model_ip=model_ip,
        session_id=session_id,
        history=state.history,
        user_message=user_message,
    )


@app.post("/api/v1/chat")
def chat_handler() -> Tuple[Any, int]:
    # 主入口流程：
    # - 校验请求参数
    # - 初始化会话数据
    # - 解析用户意图
    # - 分发到工具/聊天处理函数
    # - 按评测要求返回统一响应结构
    started = time.time()
    body = request.get_json(silent=True) or {}
    model_ip = str(body.get("model_ip", "") or "")
    session_id = str(body.get("session_id", "") or "").strip()
    user_message = str(body.get("message", "") or "").strip()

    if not session_id or not user_message:
        return jsonify({"error": "session_id and message are required"}), 400

    state = SESSION_STORE.setdefault(session_id, SessionState())
    tool_results: List[Dict[str, Any]] = []
    ensure_session_initialized(state, tool_results)

    parsed = normalize_parsed(
        parse_intent_with_model(
            model_client=model_client,
            model_ip=model_ip,
            session_id=session_id,
            message=user_message,
            history=state.history,
        )
        or {}
    )

    response_text = ""
    status = "success"
    intent = parsed.get("intent", "chat")

    # 占位符 URL 保护：若仿真服务未配置，直接返回错误提示。
    if "__" in SIM_BASE_URL and intent in {"search", "rent", "terminate", "offline", "nearby_landmarks"}:
        response_text = "仿真服务URL尚未配置，请先设置 SIM_BASE_URL。"
        status = "error"
    else:
        try:
            response_text = dispatch_intent(
                intent=intent,
                parsed=parsed,
                user_message=user_message,
                session_id=session_id,
                state=state,
                model_ip=model_ip,
                tool_results=tool_results,
            )
        except Exception as e:
            status = "error"
            response_text = f"处理失败：{e}"
            tool_results.append({"name": "handler", "success": False, "output": str(e)})

    state.history.append({"role": "user", "content": user_message})
    state.history.append({"role": "assistant", "content": response_text})

    duration_ms = int((time.time() - started) * 1000)
    return (
        jsonify(
            {
                "session_id": session_id,
                "response": response_text,
                "status": status,
                "tool_results": tool_results,
                "timestamp": int(time.time()),
                "duration_ms": duration_ms,
            }
        ),
        200,
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8191"))
    app.run(host="0.0.0.0", port=port)
