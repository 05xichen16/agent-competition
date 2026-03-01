import json
import os
import re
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
    # 每个评测会话独立维护状态：是否已初始化 + 对话历史 + 持续约束 + 最近候选。
    initialized: bool = False
    history: List[Dict[str, str]] = field(default_factory=list)
    active_filters: Dict[str, Any] = field(default_factory=dict)
    last_houses: List[str] = field(default_factory=list)


SESSION_STORE: Dict[str, SessionState] = {}
SUPPORTED_PLATFORMS = ["链家", "安居客", "58同城"]
ALLOWED_FILTER_KEYS = {
    "listing_platform",
    "district",
    "area",
    "min_price",
    "max_price",
    "bedrooms",
    "rental_type",
    "decoration",
    "orientation",
    "elevator",
    "min_area",
    "max_area",
    "subway_line",
    "subway_station",
    "max_subway_dist",
    "utilities_type",
    "commute_to_xierqi_max",
    "available_from_before",
    "page",
    "page_size",
}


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
        "house_id, platform, landmark, community, filters(object), max_distance_m(number), "
        "compare_platform(boolean), clear_fields(array[string])。"
        "filters可包含: district, area, min_price, max_price, bedrooms, rental_type, "
        "decoration, orientation, elevator, min_area, max_area, subway_station, max_subway_dist, "
        "utilities_type, commute_to_xierqi_max, available_from_before, listing_platform。"
        "若用户表达修改条件，仅返回本轮新增/修改的filters。若用户明确删除条件，请在clear_fields返回字段名。"
        "若无则留空字符串、空对象或空数组。"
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
        "compare_platform": bool(parsed.get("compare_platform", False)),
        "clear_fields": parsed.get("clear_fields", []) if isinstance(parsed.get("clear_fields"), list) else [],
    }
    if result["platform"] and "listing_platform" not in result["filters"]:
        result["filters"]["listing_platform"] = result["platform"]
    return result


def _safe_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        if isinstance(value, str):
            value = value.strip()
            if value == "":
                return None
        return int(float(value))
    except Exception:
        return None


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        if isinstance(value, str):
            value = value.strip()
            if value == "":
                return None
        return float(value)
    except Exception:
        return None


def _to_bool_string(value: Any) -> Optional[str]:
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "有", "是"}:
        return "true"
    if text in {"false", "0", "no", "n", "无", "否"}:
        return "false"
    return None


def normalize_filters(filters: Dict[str, Any]) -> Dict[str, Any]:
    # 规范 filters 的字段和值，避免非法参数影响查询稳定性。
    out: Dict[str, Any] = {}
    if not isinstance(filters, dict):
        return out
    for key, value in filters.items():
        if key not in ALLOWED_FILTER_KEYS:
            continue
        if value is None:
            continue
        if isinstance(value, str) and value.strip() == "":
            continue
        out[key] = value

    for nk in ["min_price", "max_price", "min_area", "max_area", "max_subway_dist", "commute_to_xierqi_max", "page", "page_size"]:
        if nk in out:
            iv = _safe_int(out[nk])
            if iv is None:
                out.pop(nk, None)
            else:
                out[nk] = iv

    if "elevator" in out:
        bv = _to_bool_string(out["elevator"])
        if bv is None:
            out.pop("elevator", None)
        else:
            out["elevator"] = bv

    if "listing_platform" in out and out["listing_platform"] not in SUPPORTED_PLATFORMS:
        out.pop("listing_platform", None)
    return out


def enrich_filters_from_text(message: str, filters: Dict[str, Any]) -> Dict[str, Any]:
    # 模型抽取基础上补齐常见关键条件，提升稳定性。
    text = message or ""
    out = dict(filters)

    if "district" not in out:
        district_match = re.search(r"(海淀|朝阳|通州|昌平|大兴|房山|西城|丰台|顺义|东城)", text)
        if district_match:
            out["district"] = district_match.group(1)

    if "bedrooms" not in out:
        bedroom_map = {"一居": "1", "1居": "1", "两居": "2", "2居": "2", "三居": "3", "3居": "3", "四居": "4", "4居": "4"}
        for k, v in bedroom_map.items():
            if k in text:
                out["bedrooms"] = v
                break

    if "max_price" not in out:
        max_price = re.search(r"(?:预算|最多|不超过|以内)\s*(\d+)", text)
        if max_price:
            out["max_price"] = int(max_price.group(1))

    if "min_area" not in out:
        min_area = re.search(r"(\d+)\s*(?:平米|平|㎡)\s*(?:以上|起)", text)
        if min_area:
            out["min_area"] = int(min_area.group(1))

    if "max_subway_dist" not in out:
        if "近地铁" in text:
            out["max_subway_dist"] = 800
        elif "地铁可达" in text:
            out["max_subway_dist"] = 1000

    if "rental_type" not in out:
        if "整租" in text:
            out["rental_type"] = "整租"
        elif "合租" in text:
            out["rental_type"] = "合租"

    if "decoration" not in out:
        for d in ["豪华", "精装", "简装", "毛坯", "空房"]:
            if d in text:
                out["decoration"] = d
                break

    if "elevator" not in out and "电梯" in text:
        out["elevator"] = "true"
    if "utilities_type" not in out and "民水民电" in text:
        out["utilities_type"] = "民水民电"
    return normalize_filters(out)


def extract_clear_fields(parsed_clear_fields: List[Any], message: str) -> List[str]:
    # 支持模型返回的 clear_fields，也支持文本中的“去掉xx条件”。
    clear_fields: List[str] = []
    for item in parsed_clear_fields:
        key = str(item or "").strip()
        if key in ALLOWED_FILTER_KEYS:
            clear_fields.append(key)

    text = message or ""
    if any(k in text for k in ["重置", "重新开始", "清空条件", "全部重来"]):
        return list(ALLOWED_FILTER_KEYS)
    if "去掉预算" in text or "不限制预算" in text:
        clear_fields.extend(["min_price", "max_price"])
    if "不看地铁" in text or "去掉地铁" in text:
        clear_fields.extend(["max_subway_dist", "subway_station", "subway_line"])
    if "不限制面积" in text:
        clear_fields.extend(["min_area", "max_area"])

    return list(dict.fromkeys([k for k in clear_fields if k in ALLOWED_FILTER_KEYS]))


def merge_session_filters(
    previous_filters: Dict[str, Any],
    current_filters: Dict[str, Any],
    clear_fields: List[str],
) -> Dict[str, Any]:
    # 多轮继承策略：上轮约束 + 本轮增量覆盖 - 显式清除。
    merged = dict(previous_filters or {})
    for key in clear_fields:
        merged.pop(key, None)
    for key, value in current_filters.items():
        merged[key] = value
    return normalize_filters(merged)


def wants_platform_compare(message: str, parsed: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    if parsed.get("compare_platform"):
        return True
    text = message or ""
    if any(k in text for k in ["比价", "平台对比", "各平台", "哪个便宜", "三平台", "跨平台"]):
        return True
    count = sum(1 for p in SUPPORTED_PLATFORMS if p in text)
    if count >= 2:
        return True
    if "listing_platform" in filters:
        return False
    return False


def get_house_id(item: Dict[str, Any]) -> str:
    hid = item.get("house_id") or item.get("id") or ""
    return str(hid)


def get_num_field(item: Dict[str, Any], keys: List[str]) -> Optional[float]:
    for key in keys:
        if key in item:
            val = _safe_float(item.get(key))
            if val is not None:
                return val
    return None


def get_text_field(item: Dict[str, Any], keys: List[str]) -> str:
    for key in keys:
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def compute_house_score(item: Dict[str, Any], filters: Dict[str, Any]) -> float:
    # 多维打分：硬条件命中 + 价格/通勤/地铁等软偏好。
    score = 0.0
    price = get_num_field(item, ["price", "rent", "monthly_rent"])
    area = get_num_field(item, ["area", "area_sqm"])
    subway_dist = get_num_field(item, ["subway_distance", "distance_to_subway"])
    commute = get_num_field(item, ["commute_to_xierqi", "commute_to_xierqi_minutes"])
    bedrooms = get_num_field(item, ["bedrooms", "room_count"])
    district = get_text_field(item, ["district"])
    decoration = get_text_field(item, ["decoration"])
    orientation = get_text_field(item, ["orientation"])
    utilities = get_text_field(item, ["utilities_type"])
    elevator = str(item.get("elevator", "")).lower()

    if filters.get("district") and filters["district"] in district:
        score += 14
    if filters.get("bedrooms") and bedrooms is not None and int(float(filters["bedrooms"])) == int(bedrooms):
        score += 12
    if filters.get("rental_type"):
        rental_type = get_text_field(item, ["rental_type"])
        if filters["rental_type"] in rental_type:
            score += 8
    if filters.get("decoration") and filters["decoration"] in decoration:
        score += 6
    if filters.get("orientation") and filters["orientation"] in orientation:
        score += 4
    if filters.get("utilities_type") and filters["utilities_type"] in utilities:
        score += 4
    if filters.get("elevator"):
        want_elevator = filters["elevator"] == "true"
        has_elevator = elevator in {"true", "1", "yes"}
        if want_elevator == has_elevator:
            score += 4

    if price is not None:
        max_price = _safe_float(filters.get("max_price"))
        min_price = _safe_float(filters.get("min_price"))
        if max_price is not None:
            if price <= max_price:
                score += 12
                score += max(0.0, min(6.0, (max_price - price) / max(max_price, 1) * 6))
            else:
                score -= min(10.0, (price - max_price) / max(max_price, 1) * 20)
        if min_price is not None:
            if price >= min_price:
                score += 3
            else:
                score -= 3

    if area is not None:
        min_area = _safe_float(filters.get("min_area"))
        max_area = _safe_float(filters.get("max_area"))
        if min_area is not None:
            score += 8 if area >= min_area else -6
        if max_area is not None:
            score += 4 if area <= max_area else -4

    if subway_dist is not None and _safe_float(filters.get("max_subway_dist")) is not None:
        max_subway_dist = float(filters["max_subway_dist"])
        if subway_dist <= max_subway_dist:
            score += 10
            score += max(0.0, min(4.0, (max_subway_dist - subway_dist) / max(max_subway_dist, 1) * 4))
        else:
            score -= 8

    if commute is not None and _safe_float(filters.get("commute_to_xierqi_max")) is not None:
        max_commute = float(filters["commute_to_xierqi_max"])
        if commute <= max_commute:
            score += 8
        else:
            score -= 8

    platform_count = _safe_int(item.get("_platform_count")) or 1
    if platform_count >= 2:
        score += 2  # 同房源多平台出现，通常更利于比价与稳定决策。
    return score


def rank_houses(items: List[Dict[str, Any]], filters: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not items:
        return []
    ranked: List[Tuple[float, float, Dict[str, Any]]] = []
    for item in items:
        score = compute_house_score(item, filters)
        price = get_num_field(item, ["price", "rent", "monthly_rent"])
        price_sort = price if price is not None else 10**9
        item_copy = dict(item)
        item_copy["_score"] = round(score, 3)
        ranked.append((score, price_sort, item_copy))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return [x[2] for x in ranked]


def search_compare_platforms(
    filters: Dict[str, Any],
    tool_results: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str]:
    # 跨平台策略：同条件查询三平台，按 house_id 合并并附带平台价差信息。
    merged: Dict[str, Dict[str, Any]] = {}
    for platform in SUPPORTED_PLATFORMS:
        pf = dict(filters)
        pf["listing_platform"] = platform
        pf.setdefault("page", 1)
        pf.setdefault("page_size", 50)
        ret = sim_client.search_houses(pf)
        tool_results.append({"name": f"houses_search_{platform}", "success": True, "output": ret})
        items = house_items_from_response(ret)
        for it in items:
            house_id = get_house_id(it)
            if not house_id:
                continue
            price = get_num_field(it, ["price", "rent", "monthly_rent"])
            row = merged.setdefault(
                house_id,
                {"item": dict(it), "platform_prices": {}, "platform_count": 0},
            )
            row["platform_prices"][platform] = price
            row["platform_count"] = len(row["platform_prices"])
            # 用最低价平台的记录作为该房源代表记录。
            current_best_price = get_num_field(row["item"], ["price", "rent", "monthly_rent"])
            if price is not None and (current_best_price is None or price < current_best_price):
                row["item"] = dict(it)

    candidates: List[Dict[str, Any]] = []
    for hid, row in merged.items():
        item = dict(row["item"])
        item["house_id"] = hid
        item["_platform_prices"] = row["platform_prices"]
        item["_platform_count"] = row["platform_count"]
        candidates.append(item)

    multi_platform_cnt = sum(1 for x in candidates if (_safe_int(x.get("_platform_count")) or 0) >= 2)
    summary = f"已完成三平台比价，共检索 {len(candidates)} 套房源，其中 {multi_platform_cnt} 套可跨平台比价。"
    return candidates, summary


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


def build_search_response(items: List[Dict[str, Any]], message: str, summary: str = "") -> str:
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
        extra = f" {summary}" if summary else ""
        payload = {"message": f"为您找到 {len(house_ids)} 套候选房源（最多展示5套）。{extra}".strip(), "houses": house_ids}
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


def handle_search_intent(
    parsed: Dict[str, Any],
    user_message: str,
    state: SessionState,
    tool_results: List[Dict[str, Any]],
) -> str:
    # 搜索流程：
    # 1) 有地标：先查地标，再走 nearby 房源查询
    # 2) 无地标：直接走 by_platform 通用筛选
    filters = dict(parsed.get("filters", {}))
    filters.setdefault("page", 1)
    filters.setdefault("page_size", 50)
    compare_mode = wants_platform_compare(user_message, parsed, filters)
    summary = ""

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
            ranked = rank_houses(items, filters)
            top5 = ranked[:5]
            state.last_houses = [get_house_id(x) for x in top5 if get_house_id(x)]
            return build_search_response(top5, user_message)

    if compare_mode:
        items, summary = search_compare_platforms(filters, tool_results)
    else:
        ret = sim_client.search_houses(filters)
        tool_results.append({"name": "houses_search", "success": True, "output": ret})
        items = house_items_from_response(ret)

    ranked = rank_houses(items, filters)
    top5 = ranked[:5]
    state.last_houses = [get_house_id(x) for x in top5 if get_house_id(x)]
    if top5:
        score_debug = [{"house_id": get_house_id(x), "score": x.get("_score")} for x in top5]
        tool_results.append({"name": "ranking_top5", "success": True, "output": score_debug})
    return build_search_response(top5, user_message, summary=summary)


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
        return handle_search_intent(parsed, user_message, state, tool_results)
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
    parsed["filters"] = enrich_filters_from_text(user_message, normalize_filters(parsed.get("filters", {})))

    response_text = ""
    status = "success"
    intent = parsed.get("intent", "chat")

    if intent == "search":
        clear_fields = extract_clear_fields(parsed.get("clear_fields", []), user_message)
        merged_filters = merge_session_filters(
            previous_filters=state.active_filters,
            current_filters=parsed.get("filters", {}),
            clear_fields=clear_fields,
        )
        parsed["filters"] = merged_filters
        # 若用户本轮没带分页参数，统一用稳定默认值。
        parsed["filters"].setdefault("page", 1)
        parsed["filters"].setdefault("page_size", 50)
        tool_results.append({"name": "effective_filters", "success": True, "output": parsed["filters"]})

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
            if intent == "search":
                state.active_filters = dict(parsed.get("filters", {}))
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
