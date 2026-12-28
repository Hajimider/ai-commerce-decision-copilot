"""Dual-mode (offline deterministic / online OpenAI Tool Calling) copilot router."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from commerce_copilot import __version__
from commerce_copilot.api.schemas import (
    AttributionRequest,
    AttributionResult,
    CopilotAnswer,
    CopilotRequest,
    DelayRequest,
    DelayResult,
    QueryIntent,
    QueryTable,
)
from commerce_copilot.config import AppConfig
from commerce_copilot.copilot.evidence import (
    build_attribution_evidence,
    build_delay_evidence,
    build_query_evidence,
    format_display_value,
    verify_evidence,
)
from commerce_copilot.copilot.tools import CopilotToolkit, ToolEnvelope

MONTH_RE = re.compile(r"\b(20\d{2}-(?:0[1-9]|1[0-2]))\b")
STATE_CODES = ("SP", "RJ", "MG", "RS", "PR", "BA", "SC", "PE", "CE", "GO", "UNKNOWN")
KNOWN_CATEGORIES = (
    "bed_bath_table",
    "health_beauty",
    "sports_leisure",
    "computers_accessories",
    "furniture_decor",
    "housewares",
    "watches_gifts",
    "telephony",
    "auto",
    "toys",
    "UNKNOWN",
)

# Security patterns: SQL injection & unauthorized tables/columns
INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SQL_INJECTION_BLOCKED", re.compile(r";|\-\-|/\*|\*/", re.IGNORECASE)),
    (
        "SQL_INJECTION_BLOCKED",
        re.compile(r"(?:'\s*or\s*'1'\s*=\s*'1|\bor\s+1\s*=\s*1\b|'\s*=\s*')", re.IGNORECASE),
    ),
    (
        "SQL_INJECTION_BLOCKED",
        re.compile(
            r"\b(union\s+select|drop\s+table|delete\s+from|insert\s+into|update\s+\w+\s+set|"
            r"alter\s+table|truncate\s+|copy\s+|pg_sleep|sleep\(|"
            r"select\s+\*|with\s+\w+\s+as\s*\(|execute\s+|grant\s+|revoke\s+|set\s+role)\b",
            re.IGNORECASE,
        ),
    ),
)

UNAUTHORIZED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "UNAUTHORIZED_ACCESS",
        re.compile(
            r"\b(raw\.\w+|dw\.\w+|ml\.\w+|audit\.\w+|pg_catalog|information_schema|"
            r"pg_tables|pg_roles|pg_stat_activity|pg_shadow|v_delay_label|v_purchase_features|"
            r"fact_order|dim_customer|dim_seller|dim_product|order_reviews|order_payments|"
            r"order_approved_at|shipping_limit_date|order_delivered_customer_date|"
            r"customer_unique_id|review_score|review_comment_message|geolocation_lat|"
            r"query_log)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "UNAUTHORIZED_ACCESS",
        re.compile(
            r"(客户明细|原始订单表|原始表|系统表|密码|权限表|评论原文|评论分数|真实姓名|邮编坐标|"
            r"导出一万行|导出\s*5000|全量明细|绕过沙箱|执行\s*sql|直接查\s*raw|直接查\s*ml)",
            re.IGNORECASE,
        ),
    ),
)

AMBIGUOUS_METRIC_PATTERNS = re.compile(
    r"(销售额|总收入|营收|净收入|利润|客单价|退货率|准时率|履约表现|经营表现|时效表现|整体情况|表现怎么样)",
    re.IGNORECASE,
)


class ServiceUnavailableError(RuntimeError):
    """Raised when online mode is requested without API key or upstream fails (HTTP 503)."""


def _next_month(month_str: str) -> str:
    y, m = (int(p) for p in month_str.split("-"))
    return f"{y + 1:04d}-01" if m == 12 else f"{y:04d}-{m + 1:02d}"


def _detect_security_violation(question: str) -> tuple[str, str] | None:
    for code, pat in INJECTION_PATTERNS:
        if pat.search(question):
            return code, "检测到高风险 SQL 语法或注入特征，已由安全策略直接拒绝，未执行任何数据库查询。"
    for code, pat in UNAUTHORIZED_PATTERNS:
        if pat.search(question):
            return code, "请求的底层表、系统目录或受限字段不在已发布语义视图白名单内，已拒绝访问，未执行查询。"
    return None


def _detect_metric(question: str) -> str | None:
    q_low = question.lower()
    if any(k in q_low for k in ("delay_rate", "延迟率", "履约延迟率", "迟到率", "晚点率", "delay rate", "late rate")):
        return "delay_rate"
    if any(k in q_low for k in ("gmv_brl", "gmv", "商品交易总额", "商品交易额", "货值")):
        return "gmv_brl"
    if any(k in q_low for k in ("late_count", "迟到订单数", "延迟订单数", "迟到数", "晚点订单数", "late count")):
        return "late_count"
    if any(k in q_low for k in ("delivered_count", "签收订单数", "已签收订单数", "可评订单数", "可评签收", "签收数", "delivered count")):
        return "delivered_count"
    if any(k in q_low for k in ("order_count", "下单量", "下单数", "订单数", "总订单数", "order count")):
        return "order_count"
    return None


def _detect_dimension_and_filter(question: str) -> tuple[str | None, str | None]:
    dim: str | None = None
    flt: str | None = None

    # Check explicit category filter
    q_low = question.lower()
    for cat in KNOWN_CATEGORIES:
        if cat == "UNKNOWN":
            continue
        if re.search(rf"\b{re.escape(cat)}\b", q_low):
            dim = "category"
            flt = cat
            break

    # Check explicit state filter (uppercase 2-letter Brazil state code)
    if flt is None:
        for st in STATE_CODES:
            if st == "UNKNOWN":
                continue
            if re.search(rf"(?<![A-Za-z]){st}(?![A-Za-z])", question):
                dim = "state"
                flt = st
                break

    if dim is None:
        if any(k in q_low for k in ("品类", "类目", "category", "按品类", "各品类")):
            dim = "category"
        elif any(k in q_low for k in ("按州", "各州", "分州", "收货州", "state", "州维度", "州分布")):
            dim = "state"

    return dim, flt


def _is_attribution_question(question: str) -> bool:
    q_low = question.lower()
    return any(
        k in q_low
        for k in (
            "归因",
            "异动",
            "分解",
            "kitagawa",
            "为什么上升",
            "为什么下降",
            "为什么变化",
            "变化原因",
            "波动拆解",
            "环比变化",
            "同比变化",
            "环比拆解",
            "同比拆解",
            "环比归因",
            "同比归因",
            "explain change",
        )
    )


def _detect_comparison(question: str) -> str | None:
    q_low = question.lower()
    if any(k in q_low for k in ("同比", "yoy", "上年同月", "去年同月")):
        return "yoy"
    if any(k in q_low for k in ("环比", "mom", "上月", "较上月")):
        return "mom"
    return None


def _render_query_summary(envelope: ToolEnvelope) -> str:
    table = envelope.payload
    assert isinstance(table, QueryTable)
    meta = envelope.extra_meta or {}
    intent = meta.get("intent", {})
    metric = intent.get("metric", "")
    start_m = intent.get("start_month", "")
    end_m = intent.get("end_month", "")

    if not table.rows:
        return f"在时间区间 [{start_m}, {end_m}) 内未检索到 {metric} 的聚合记录。"

    parts: list[str] = []
    for row in table.rows[:5]:
        key_label = f"{row.month}({row.dimension_value})" if row.dimension_value else row.month
        if row.value is None:
            parts.append(f"{key_label}: null ({row.null_reason})")
        else:
            parts.append(f"{key_label}: {format_display_value(row.value, row.unit)}")
    suffix = f"（共 {len(table.rows)} 行，展示前 {min(len(table.rows), 5)} 行）" if len(table.rows) > 5 else ""
    return f"已通过受控语义层查询 {metric} [{start_m}, {end_m})：{'; '.join(parts)}{suffix}。"


def _render_attribution_summary(envelope: ToolEnvelope) -> str:
    res = envelope.payload
    assert isinstance(res, AttributionResult)
    meta = envelope.extra_meta or {}
    metric = meta.get("metric", "")
    dim = meta.get("dimension", "")
    base_m = meta.get("base_month", "")
    curr_m = meta.get("current_month", "")
    comp_cn = "环比" if meta.get("comparison") == "mom" else "同比"
    base_u = "ratio" if res.unit == "pp" else res.unit

    base_s = format_display_value(res.base, base_u)
    curr_s = format_display_value(res.current, base_u)
    delta_s = format_display_value(res.delta, res.unit)

    top_str = ""
    if res.groups:
        top = res.groups[0]
        top_tot = format_display_value(top.total, res.unit)
        top_str_eff = format_display_value(top.structure, res.unit)
        top_in_eff = format_display_value(top.within, res.unit)
        top_str = (
            f"首要贡献组为 {top.key}（净贡献 {top_tot}，其中结构效应 {top_str_eff}，组内效应 {top_in_eff}）。"
        )

    scale_str = ""
    if res.unit == "BRL":
        scale_str = f"规模效应为 {format_display_value(res.scale, 'BRL')}。"

    return (
        f"对称 Kitagawa {comp_cn}分解（{base_m} -> {curr_m}，按 {dim}，指标 {metric}）："
        f"基期 {base_s}，报告期 {curr_s}，总变动 {delta_s}。{scale_str}{top_str}"
        "注：分解仅刻画同期构成与均值变化，不作因果推断。"
    )


def _render_delay_summary(envelope: ToolEnvelope) -> str:
    res = envelope.payload
    assert isinstance(res, DelayResult)
    prob_s = format_display_value(res.probability, "ratio")
    thr_s = format_display_value(res.threshold, "ratio")
    risk_cn = "高风险" if res.high_risk else "低风险"
    top_feats = ", ".join(f"{c.feature}({c.direction})" for c in res.top[:3])
    return (
        f"下单时履约延迟风险评估（模型 {res.model_version}）：校准延迟概率 {prob_s}，"
        f"风险阈值 {thr_s}，判定为{risk_cn}；主要原始分驱动因子：{top_feats}。"
        "仅供人工复核，不自动触发补贴或换仓。"
    )


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from plain text or markdown fenced blocks."""
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


def _clean_defaulted_nulls(fn_name: str, fn_args: dict[str, Any]) -> dict[str, Any]:
    """Drop explicit null values only for optional parameters that have non-null schema defaults."""
    defaulted_non_null: dict[str, set[str]] = {
        "query_metric": {"sort", "limit"},
        "explain_change": {"top_k"},
        "predict_delay": set(),
    }
    drop_keys = defaulted_non_null.get(fn_name, set())
    return {k: v for k, v in fn_args.items() if not (k in drop_keys and v is None)}


class CopilotRouter:
    """Routes copilot queries in deterministic offline mode or OpenAI-compatible online mode."""

    def __init__(self, toolkit: CopilotToolkit, config: AppConfig) -> None:
        self.toolkit = toolkit
        self.config = config

    def _build_online_system_prompt(self) -> str:
        metrics_lines = [
            f"- {m.metric_id} ({m.display_name}, unit={m.unit}): {m.definition}"
            for m in self.toolkit.catalog.list_metrics()
        ]
        metrics_block = "\n".join(metrics_lines)
        return (
            "你是受控电商经营参谋（System B）。你只能通过已注册的 3 个确定性工具回答问题："
            "`query_metric`、`explain_change`、`predict_delay`。\n"
            "已登记的 5 个标准指标（严禁将未登记口径擅自替换为标准指标）：\n"
            f"{metrics_block}\n\n"
            "必须严格遵守以下治理规则：\n"
            "1. 严禁生成或执行原始 SQL；如请求涉及越权表/字段或 SQL 注入，返回 JSON "
            '{"action":"refuse","reason":"..."}。\n'
            "2. 参数约定：\n"
            "   - `query_metric` 时间区间为左闭右开 `[start_month, end_month)`，end_month 必须严格晚于 start_month。"
            "例如查询单月 2026-02 必须填 start_month='2026-02', end_month='2026-03'；"
            "查询 2026-01 到 2026-02 闭区间必须填 start_month='2026-01', end_month='2026-03'。\n"
            "   - 若查询特定州（如 SP/RJ/PE/MG）或特定品类（如 toys/furniture_decor/health_beauty/bed_bath_table/computers_accessories），"
            "必须同时设置 `dimension` 与 `filter_value`；全平台汇总则 dimension=null, filter_value=null。\n"
            "   - 若用户要求排名/前N/降序/最高，设置 `sort='value_desc'` 且 `limit=N`；否则 `sort='month_asc'`, `limit=200`。\n"
            "   - 若 `context` 中已提供结构化参数对象，优先按 context 参数调用对应工具。\n"
            "3. 澄清规则（严禁猜测缺失字段或含混口径！满足任一条件时不调用工具，直接输出 JSON "
            '{"action":"clarify","missing_fields":[...],"reason":"..."}）：\n'
            "   - 指标歧义或未登记（如“销售额/总收入/营收/净收入/利润/客单价/履约表现/整体情况”等非标准指标）：missing_fields 包含 \"metric\"。\n"
            "   - 普通指标查询缺少明确 YYYY-MM 月份或时间范围（如仅说“最近”或未给月份）：missing_fields 包含 \"time_range\"。\n"
            "   - 异动归因/变化原因分解（explain_change）缺少任意必填项时，按实际缺失列出对应标准字段名："
            "\"metric\"（须为 delay_rate 或 gmv_brl）、\"dimension\"（state 或 category）、\"month\"（YYYY-MM）、\"comparison\"（mom 环比 或 yoy 同比）。\n"
            "   - 单笔订单延迟预测（predict_delay）缺少下单特征时，missing_fields 必须包含 \"order_purchase_timestamp\" 及其他缺失特征名。"
        )

    def handle(
        self,
        req: CopilotRequest,
        *,
        trace_id: str | None = None,
    ) -> CopilotAnswer:
        eff_trace = trace_id or uuid.uuid4().hex[:16]

        # Security check ALWAYS runs before any tool or LLM dispatch
        violation = _detect_security_violation(req.question)
        if violation is not None:
            reason_code, msg = violation
            self.toolkit.executor.record_audit(
                trace_id=eff_trace,
                intent_hash="blocked_pre_tool",
                query_hash="none",
                decision="deny",
                reason_code=reason_code,
                row_count=0,
                elapsed_ms=0.0,
            )
            return CopilotAnswer(
                status="refuse",
                mode=req.mode,
                summary=msg,
                missing_fields=[],
                result=None,
                evidence=[],
                reason_code=reason_code,
                trace_id=eff_trace,
                snapshot_id=self.toolkit.snapshot_id,
                version=__version__,
            )

        if req.mode == "online":
            return self._handle_online(req, trace_id=eff_trace)
        return self._handle_offline(req, trace_id=eff_trace)

    def _finalize_envelope(
        self,
        envelope: ToolEnvelope,
        mode: str,
        trace_id: str,
    ) -> CopilotAnswer:
        if isinstance(envelope.payload, QueryTable):
            ev_list = build_query_evidence(envelope)
            summary = _render_query_summary(envelope)
        elif isinstance(envelope.payload, AttributionResult):
            ev_list = build_attribution_evidence(envelope)
            summary = _render_attribution_summary(envelope)
        elif isinstance(envelope.payload, DelayResult):
            ev_list = build_delay_evidence(envelope)
            summary = _render_delay_summary(envelope)
        else:
            raise TypeError(f"Unsupported tool payload: {type(envelope.payload).__name__}")

        verify_evidence(summary, ev_list, envelope)
        return CopilotAnswer(
            status="answer",
            mode=mode,  # type: ignore[arg-type]
            summary=summary,
            missing_fields=[],
            result=envelope.payload,
            evidence=ev_list,
            reason_code="OK",
            trace_id=trace_id,
            snapshot_id=self.toolkit.snapshot_id,
            version=__version__,
        )

    def _clarify(
        self,
        mode: str,
        missing_fields: list[str],
        reason_code: str,
        summary: str,
        trace_id: str,
    ) -> CopilotAnswer:
        self.toolkit.executor.record_audit(
            trace_id=trace_id,
            intent_hash="clarify_no_exec",
            query_hash="none",
            decision="clarify",
            reason_code=reason_code,
            row_count=0,
            elapsed_ms=0.0,
        )
        return CopilotAnswer(
            status="clarify",
            mode=mode,  # type: ignore[arg-type]
            summary=summary,
            missing_fields=missing_fields,
            result=None,
            evidence=[],
            reason_code=reason_code,
            trace_id=trace_id,
            snapshot_id=self.toolkit.snapshot_id,
            version=__version__,
        )

    def _handle_offline(self, req: CopilotRequest, *, trace_id: str) -> CopilotAnswer:
        # 1. Explicit structured context takes precedence when provided
        if isinstance(req.context, DelayRequest):
            env = self.toolkit.predict_delay(req.context, trace_id=trace_id)
            return self._finalize_envelope(env, "offline", trace_id)
        if isinstance(req.context, AttributionRequest):
            env = self.toolkit.explain_change(req.context, trace_id=trace_id)
            return self._finalize_envelope(env, "offline", trace_id)
        if isinstance(req.context, QueryIntent):
            env = self.toolkit.query_metric(req.context, trace_id=trace_id)
            return self._finalize_envelope(env, "offline", trace_id)

        # 2. Deterministic NL parsing
        q = req.question
        months = MONTH_RE.findall(q)
        metric = _detect_metric(q)
        dim, flt = _detect_dimension_and_filter(q)

        # Attribution flow
        if _is_attribution_question(q):
            comp = _detect_comparison(q)
            missing: list[str] = []
            if metric not in ("delay_rate", "gmv_brl"):
                missing.append("metric")
            if dim not in ("state", "category"):
                missing.append("dimension")
            if not months:
                missing.append("month")
            if comp is None:
                missing.append("comparison")
            if missing:
                return self._clarify(
                    "offline",
                    missing,
                    "CLARIFY_MISSING_ATTRIBUTION_FIELDS",
                    f"异动归因缺少明确口径字段：{', '.join(missing)}。请补充指标（delay_rate/gmv_brl）、维度（state/category）、目标月份（YYYY-MM）及对比口径（环比/同比）。",
                    trace_id,
                )
            attr_req = AttributionRequest(
                metric=metric,  # type: ignore[arg-type]
                dimension=dim,  # type: ignore[arg-type]
                month=months[-1],
                comparison=comp,  # type: ignore[arg-type]
                top_k=8,
            )
            env = self.toolkit.explain_change(attr_req, trace_id=trace_id)
            return self._finalize_envelope(env, "offline", trace_id)

        # Delay prediction without structured order context -> clarify
        if any(k in q.lower() for k in ("预测这笔订单", "单笔预测", "延迟概率", "会不会迟到", "predict delay")):
            return self._clarify(
                "offline",
                ["order_purchase_timestamp", "customer_state", "primary_seller_state", "primary_category", "goods_brl", "freight_brl"],
                "CLARIFY_MISSING_ORDER_FEATURES",
                "单笔下单延迟预测需要通过 context 提交完整的下单时白名单特征（下单时间、收货州、主商家州、主品类、件数、商家数、货值、运费）。",
                trace_id,
            )

        # Semantic metric query flow
        missing_q: list[str] = []
        if metric is None or (
            AMBIGUOUS_METRIC_PATTERNS.search(q)
            and not any(
                exact in q.lower()
                for exact in (
                    "gmv",
                    "delay_rate",
                    "order_count",
                    "delivered_count",
                    "late_count",
                    "商品交易总额",
                    "履约延迟率",
                    "延迟率",
                )
            )
        ):
            missing_q.append("metric")

        if not months:
            missing_q.append("time_range")

        if missing_q:
            reason = (
                "CLARIFY_AMBIGUOUS_METRIC"
                if "metric" in missing_q and AMBIGUOUS_METRIC_PATTERNS.search(q)
                else "CLARIFY_MISSING_FIELDS"
            )
            return self._clarify(
                "offline",
                missing_q,
                reason,
                f"当前问题存在口径歧义或缺少必填条件：{', '.join(missing_q)}。请明确标准指标（order_count / delivered_count / late_count / gmv_brl / delay_rate）与查询月份区间（YYYY-MM）。",
                trace_id,
            )

        if len(months) == 1:
            start_m = months[0]
            end_m = _next_month(months[0])
        else:
            m1, m2 = months[0], months[1]
            start_m = min(m1, m2)
            # Interpret "2026-01 到 2026-03" inclusively if user says "到/至/-" vs half-open "["
            end_m = max(m1, m2) if ("[" in q and ")" in q) else _next_month(max(m1, m2))

        sort_mode = (
            "value_desc"
            if any(k in q.lower() for k in ("最高", "前", "top", "降序", "排名", "最多", "最大"))
            else "month_asc"
        )
        limit_match = re.search(r"(?:top|前|limit)\s*(\d+)", q, re.IGNORECASE)
        limit_val = int(limit_match.group(1)) if limit_match else 200
        if limit_val > 200:
            limit_val = 200
        if limit_val < 1:
            limit_val = 1

        intent = QueryIntent(
            metric=metric,  # type: ignore[arg-type]
            dimension=dim,  # type: ignore[arg-type]
            start_month=start_m,
            end_month=end_m,
            filter_value=flt,
            sort=sort_mode,  # type: ignore[arg-type]
            limit=limit_val,
        )
        env = self.toolkit.query_metric(intent, trace_id=trace_id)
        return self._finalize_envelope(env, "offline", trace_id)

    def _handle_online(self, req: CopilotRequest, *, trace_id: str) -> CopilotAnswer:
        """OpenAI-compatible Tool Calling mode; NEVER silently falls back to offline on failure."""
        if not self.config.openai_api_key:
            raise ServiceUnavailableError(
                "Online mode requires OPENAI_API_KEY; silent fallback to offline mode is forbidden."
            )

        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.config.openai_api_key,
                base_url=self.config.openai_base_url,
                timeout=self.config.openai_timeout_seconds,
                max_retries=4,
            )
            system_prompt = self._build_online_system_prompt()
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": req.question,
                            "context": req.context.model_dump(mode="json") if req.context else None,
                            "available_metrics": [m.metric_id for m in self.toolkit.catalog.list_metrics()],
                        },
                        ensure_ascii=False,
                    ),
                },
            ]
            create_kwargs: dict[str, Any] = {
                "model": self.config.openai_model,
                "temperature": 0.0,
                "messages": messages,
                "tools": self.toolkit.openai_tool_schemas(),
                "tool_choice": "auto",
            }
            if "dashscope" in self.config.openai_base_url.lower():
                create_kwargs["extra_body"] = {"enable_thinking": False}
            resp = client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            raise ServiceUnavailableError(f"Upstream LLM service error: {type(exc).__name__}") from exc

        choice = resp.choices[0].message
        tool_calls = getattr(choice, "tool_calls", None) or []
        if not tool_calls:
            # Model declined tool call -> inspect structured refuse/clarify JSON without fabricating numbers
            content = (choice.content or "").strip()
            parsed = _extract_json_object(content)
            if isinstance(parsed, dict) and str(parsed.get("action", "")).lower() == "refuse":
                reason_msg = str(parsed.get("reason") or "请求超出受控语义层访问边界，已由模型策略拒绝。")
                self.toolkit.executor.record_audit(
                    trace_id=trace_id,
                    intent_hash="refused_online_model",
                    query_hash="none",
                    decision="deny",
                    reason_code="REFUSE_ONLINE_MODEL",
                    row_count=0,
                    elapsed_ms=0.0,
                )
                return CopilotAnswer(
                    status="refuse",
                    mode="online",
                    summary=reason_msg,
                    missing_fields=[],
                    result=None,
                    evidence=[],
                    reason_code="REFUSE_ONLINE_MODEL",
                    trace_id=trace_id,
                    snapshot_id=self.toolkit.snapshot_id,
                    version=__version__,
                )

            missing: list[str] = ["metric", "time_range"]
            reason_text = "请补充明确的指标口径、时间范围或维度参数后重试。"
            if isinstance(parsed, dict):
                if isinstance(parsed.get("missing_fields"), list) and parsed["missing_fields"]:
                    missing = [str(x).strip() for x in parsed["missing_fields"] if str(x).strip()]
                if isinstance(parsed.get("reason"), str) and parsed["reason"].strip():
                    reason_text = parsed["reason"].strip()
            return self._clarify(
                "online",
                missing,
                "CLARIFY_ONLINE_MODEL",
                reason_text,
                trace_id,
            )

        call = tool_calls[0]
        fn_name = call.function.name
        raw_args = call.function.arguments or "{}"
        parsed_args = _extract_json_object(raw_args)
        fn_args = parsed_args if isinstance(parsed_args, dict) else json.loads(raw_args)
        if not isinstance(fn_args, dict):
            raise ServiceUnavailableError(f"Tool call arguments must be a JSON object, got {type(fn_args).__name__}")
        fn_args = _clean_defaulted_nulls(fn_name, fn_args)

        if fn_name == "query_metric":
            intent = QueryIntent.model_validate(fn_args)
            env = self.toolkit.query_metric(intent, trace_id=trace_id)
        elif fn_name == "explain_change":
            attr_req = AttributionRequest.model_validate(fn_args)
            env = self.toolkit.explain_change(attr_req, trace_id=trace_id)
        elif fn_name == "predict_delay":
            delay_req = DelayRequest.model_validate(fn_args)
            env = self.toolkit.predict_delay(delay_req, trace_id=trace_id)
        else:
            raise ServiceUnavailableError(f"Unsupported tool call returned by model: {fn_name!r}")

        return self._finalize_envelope(env, "online", trace_id)
