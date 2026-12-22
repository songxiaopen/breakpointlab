"""AI 解读：离线规则引擎 + 可选接入 OpenAI 兼容接口。"""

import os
from uuid import uuid4
from ai_quota import AIError, reserve
from urllib.parse import urlsplit

import requests
import streamlit as st
from core import FCN, SURF_CN, h2h_rate

DEEPSEEK = "https://api.deepseek.com"
OPENAI = "https://api.openai.com/v1"


def shared_secret():
    try:
        return str(st.secrets.get("DEEPSEEK_API_KEY", "")).strip()
    except (FileNotFoundError, KeyError):
        return ""


def shared_limits():
    try:
        daily = int(st.secrets.get("AI_DAILY_LIMIT", 20))
        per = int(st.secrets.get("AI_SESSION_LIMIT", 3))
    except (ValueError, TypeError, OverflowError):
        return 0, 0
    return max(0, daily), max(0, min(per, daily))


def configure_ai():
    provider = st.selectbox("API 服务商", ["DeepSeek", "OpenAI", "其他兼容服务"])
    if provider == "DeepSeek":
        base = DEEPSEEK
        model = st.selectbox("模型", ["deepseek-flash", "deepseek-v4-pro"])
        st.caption("请求发送至 api.deepseek.com")
    elif provider == "OpenAI":
        base = OPENAI
        model = st.text_input("模型", "gpt-4o-mini", key="openai_model")
        st.caption("请求发送至 api.openai.com")
    else:
        base = st.text_input("API Base", placeholder="https://example.com/v1").strip().rstrip("/")
        model = st.text_input("模型", key="custom_model")
    key = st.text_input(
        "API Key",
        type="password",
        key=f"ai_password_{provider}_{base}",
        help="请使用所选服务商的密钥。仅保留在当前会话中。",
    ).strip()
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    if not key and provider == "OpenAI":
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if key:
            st.caption("使用服务端 OpenAI 配置。")
    previous = st.session_state.pop("llm", None)
    cfg = dict(base=base, model=model.strip(), key=key) if key and base and model.strip() else None
    if not key and provider == "DeepSeek" and model == "deepseek-flash" and shared_secret():
        daily, per = shared_limits()
        if daily and per:
            cfg = dict(base=DEEPSEEK, model="deepseek-flash", shared=True)
    if cfg != previous:
        st.session_state.pop("ai_text", None)
        st.session_state.pop("connection_result", None)
    if not cfg:
        st.caption("填好服务商、模型和密钥后可测试连接。未配置时使用本地解读。")
        return
    st.session_state["llm"] = cfg
    if cfg.get("shared"):
        st.success("已配置共享 DeepSeek · 无需填写密钥")
        st.caption(f"本会话每天 {per} 次，全站每天 {daily} 次，北京时间零点重置。请求间隔 15 秒，失败请求也计次。")
        return
    if st.button("测试连接", help="发送一次简短的模型请求，可能产生少量 API 费用。"):
        with st.spinner("正在测试模型…"):
            try:
                call_llm("只回复 OK", cfg, probe=True)
                st.session_state.connection_result = (True, "连接成功，模型已回复。")
            except AIError as exc:
                st.session_state.connection_result = (False, str(exc))
    result = st.session_state.get("connection_result")
    if result:
        (st.success if result[0] else st.error)(result[1])
    else:
        st.caption("已填写，尚未测试连接。")
    st.caption("在 AI Coach 开启「追加 AI 解读」后提问，或在 Match Lab 点击生成解读。")


def call_llm(prompt, cfg, *, probe=False):
    shared = cfg.get("shared", False)
    if shared:
        if probe or cfg.get("base") != DEEPSEEK or cfg.get("model") != "deepseek-flash":
            raise AIError("共享调用仅支持 DeepSeek Flash 解读。")
        if len(prompt) > 5000:
            raise AIError("问题和数据过长，请缩短问题。")
    base = cfg["base"].strip().rstrip("/")
    try:
        parts = urlsplit(base)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username
            or parts.password
            or parts.query
            or parts.fragment
        ):
            raise ValueError
    except ValueError:
        raise AIError("请填写有效的 HTTPS API 地址，不要附带密钥或查询参数。") from None
    key = shared_secret() if shared else cfg["key"].strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise AIError("密钥格式错误，请检查空格、换行及全角字符。")
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    messages = [{"role": "user", "content": prompt}]
    if not probe:
        messages.insert(
            0,
            {
                "role": "system",
                "content": "你是 ATP 网球数据分析师，用中文写 150–220 字解读。仅依据给定数字，使用中文字段名，概率差以百分点表示，不编造数据，不给投注建议。",
            },
        )
    payload = {"model": cfg["model"].strip(), "messages": messages, "stream": False}
    if base == DEEPSEEK:
        payload["thinking"] = {"type": "disabled"}
        payload["max_tokens"] = 16 if probe else 900
    if shared:
        payload["max_tokens"] = 500
        session = st.session_state.setdefault("_shared_session", uuid4().hex)
        reserve(session, *shared_limits())
    try:
        response = requests.post(
            url,
            json=payload,
            headers={"Authorization": "Bearer " + key},
            timeout=(8, 65),
            allow_redirects=False,
        )
    except requests.Timeout:
        raise AIError("模型响应超时，请稍后重试或切换较快的模型。") from None
    except (requests.RequestException, ValueError):
        raise AIError("无法连接模型服务，请检查接口地址及网络。") from None
    status = response.status_code
    if status != 200:
        hints = {
            400: "请求参数错误，请核对服务商和模型名。",
            401: "认证失败，请确认密钥有效且与服务商匹配。",
            402: "API 余额不足，请检查该服务商的 API 账户余额。",
            403: "访问被拒绝，请检查账号权限和服务可用地区。",
            404: "找不到模型或接口，请核对模型名和 API 地址。",
            422: "请求参数不受支持，请检查模型配置。",
            429: "请求过于频繁或额度受限，请检查配额并稍后重试。",
        }
        hint = hints.get(
            status,
            "模型服务异常，请稍后重试。" if status >= 500 else "请检查服务商、模型和 API 地址。",
        )
        raise AIError(f"HTTP {status} · {hint}")
    try:
        text = response.json()["choices"][0]["message"]["content"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError
        return text.strip()
    except (KeyError, IndexError, ValueError, TypeError):
        raise AIError("接口未返回有效文本，请确认支持 Chat Completions 并检查模型配置。") from None


def build_prompt(states, h2h, a, b, court, p, xr):
    sa, sb = states[a], states[b]
    _, wa, wb = h2h_rate(h2h, a, b)
    lines = [
        f"比赛：{sa['name']}（A）vs {sb['name']}（B），场地 {SURF_CN[court]}",
        f"模型给 A 的胜率：{p * 100:.1f}%，B：{(1 - p) * 100:.1f}%",
        "因素贡献（百分点，正=利好 A）："
        + "，".join(f"{FCN[k].split()[0]} {v:+.1f}" for k, v in sorted(xr.items(), key=lambda kv: -abs(kv[1]))),
        f"A：近10场 {sa['form'] * 100:.0f}%、{SURF_CN[court]}胜率 {sa['surf'][court] * 100:.0f}%、积分 {int(sa['pts'])}",
        f"B：近10场 {sb['form'] * 100:.0f}%、{SURF_CN[court]}胜率 {sb['surf'][court] * 100:.0f}%、积分 {int(sb['pts'])}",
        f"两人 2024 年以来交手 {wa + wb} 次，A {wa} 胜、B {wb} 胜",
    ]
    body = "\n".join(lines)
    return (
        body
        + "\n\n请基于以上数据写一段中文解读：先给结论，再解释 2-3 个关键因素，最后提醒不确定性的来源。不要编造数据。"
    )


def ai_commentary(states, h2h, a, b, court, p, xr):
    """离线解读引擎：把概率和因素贡献翻译成人话，不联网。"""
    sa, sb = states[a], states[b]
    rate, wa, wb = h2h_rate(h2h, a, b)
    pos = sorted([(k, v) for k, v in xr.items() if v > 0.5], key=lambda x: -x[1])
    neg = sorted([(k, v) for k, v in xr.items() if v < -0.5], key=lambda x: x[1])
    gap = abs(p - 0.5)

    L = []
    L.append(
        f"在{SURF_CN[court]}上，模型给 <b>{sa['name']}</b> 的胜率是 <b>{p * 100:.1f}%</b>，"
        f"{sb['name']} 是 {(1 - p) * 100:.1f}%。"
        + (
            "这是一场五五开的对话，任何单一因素都可能左右结果。"
            if gap < 0.04
            else "模型的倾向比较明确。"
            if gap > 0.15
            else "模型略偏向一方，但远没到无悬念的程度。"
        )
    )
    if pos:
        L.append(
            "支撑这一判断的主要是：" + "、".join(f"{FCN[k].split()[0]}（+{v:.1f} 个百分点）" for k, v in pos[:3]) + "。"
        )
    if neg:
        L.append(
            "但反向的力量也不小："
            + "、".join(f"{FCN[k].split()[0]}（{v:.1f} 个百分点）" for k, v in neg[:3])
            + "——这几项对 A 方是不利的。"
        )
    if not pos and not neg:
        L.append("各项因素几乎全部中性，模型的概率主要来自双方整体水平的细微差异。")

    L.append(
        f"数据事实：两人 2024 年以来交手 {wa + wb} 次，{sa['name']} {wa} 胜、{sb['name']} {wb} 胜；"
        f"近 10 场状态 {sa['form'] * 100:.0f}% 对 {sb['form'] * 100:.0f}%；"
        f"{SURF_CN[court]}胜率 {sa['surf'][court] * 100:.0f}% 对 {sb['surf'][court] * 100:.0f}%。"
    )
    return L
