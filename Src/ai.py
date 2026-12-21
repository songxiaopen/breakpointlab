"""AI 解读：离线规则引擎 + 可选接入 OpenAI 兼容接口。"""
import urllib.error
import urllib.request
import json

import streamlit as st

from core import FCN, SURF_CN, h2h_rate


def build_prompt(states, h2h, a, b, court, p, xr):
    sa, sb = states[a], states[b]
    _, wa, wb = h2h_rate(h2h, a, b)
    lines = [
        f"比赛：{sa['name']}（A）vs {sb['name']}（B），场地 {SURF_CN[court]}",
        f"模型给 A 的胜率：{p*100:.1f}%，B：{(1-p)*100:.1f}%",
        "因素贡献（百分点，正=利好 A）：" + "，".join(
            f"{FCN[k].split()[0]} {v:+.1f}" for k, v in sorted(xr.items(), key=lambda kv: -abs(kv[1]))),
        f"A：近10场 {sa['form']*100:.0f}%、{SURF_CN[court]}胜率 {sa['surf'][court]*100:.0f}%、积分 {int(sa['pts'])}",
        f"B：近10场 {sb['form']*100:.0f}%、{SURF_CN[court]}胜率 {sb['surf'][court]*100:.0f}%、积分 {int(sb['pts'])}",
        f"两人 2024 年以来交手 {wa+wb} 次，A {wa} 胜、B {wb} 胜",
    ]
    body = "\n".join(lines)
    return body + "\n\n请基于以上数据写一段中文解读：先给结论，再解释 2-3 个关键因素，最后提醒不确定性的来源。不要编造数据。"


def call_llm(prompt, cfg):
    """调用 OpenAI 兼容接口。只用标准库，不额外装包。"""
    import json
    import urllib.request

    url = cfg["base"].rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": "你是 ATP 网球数据分析师，用中文写 150–220 字解读。"
                                          "要求：全部用中文表述，不要出现 form/surface/ranking 这类英文"
                                          "字段名；单位统一说「百分点」；只基于给定数字，不编造；"
                                          "不给投注建议。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.6,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + cfg["key"],
    })
    import urllib.error
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore")[:300]
        raise RuntimeError(f"HTTP {exc.code} · {detail}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"连不上 {url}：{exc.reason}") from None
    return data["choices"][0]["message"]["content"]


def ai_commentary(states, h2h, a, b, court, p, xr):
    """离线解读引擎：把概率和因素贡献翻译成人话，不联网。"""
    sa, sb = states[a], states[b]
    rate, wa, wb = h2h_rate(h2h, a, b)
    pos = sorted([(k, v) for k, v in xr.items() if v > 0.5], key=lambda x: -x[1])
    neg = sorted([(k, v) for k, v in xr.items() if v < -0.5], key=lambda x: x[1])
    gap = abs(p - 0.5)

    L = []
    L.append(
        f"在{SURF_CN[court]}上，模型给 <b>{sa['name']}</b> 的胜率是 <b>{p*100:.1f}%</b>，"
        f"{sb['name']} 是 {(1-p)*100:.1f}%。"
        + ("这是一场五五开的对话，任何单一因素都可能左右结果。" if gap < 0.04
           else "模型的倾向比较明确。" if gap > 0.15
           else "模型略偏向一方，但远没到无悬念的程度。")
    )
    if pos:
        L.append("支撑这一判断的主要是：" + "、".join(
            f"{FCN[k].split()[0]}（+{v:.1f} 个百分点）" for k, v in pos[:3]) + "。")
    if neg:
        L.append("但反向的力量也不小：" + "、".join(
            f"{FCN[k].split()[0]}（{v:.1f} 个百分点）" for k, v in neg[:3])
            + "——这几项对 A 方是不利的。")
    if not pos and not neg:
        L.append("各项因素几乎全部中性，模型的概率主要来自双方整体水平的细微差异。")

    L.append(
        f"数据事实：两人 2024 年以来交手 {wa + wb} 次，{sa['name']} {wa} 胜、{sb['name']} {wb} 胜；"
        f"近 10 场状态 {sa['form']*100:.0f}% 对 {sb['form']*100:.0f}%；"
        f"{SURF_CN[court]}胜率 {sa['surf'][court]*100:.0f}% 对 {sb['surf'][court]*100:.0f}%。"
    )
    return L

