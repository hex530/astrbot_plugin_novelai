# -*- coding: utf-8 -*-
"""
webui
=====
画图插件的控制台后端：连通性诊断 / 角色形象管理 / 生图记录。

诊断的核心思路：**把"画图失败"拆成一条链，一节一节单独验，第一个断的地方就是病因。**
以前排查只能看到最终那句 "NovelAI请求失败: Cannot connect to host"，
根本分不清是梯子没开、机场节点挂了、还是 Token 填错了——这三件事的修法完全不同。

链条顺序（后面的检查依赖前面的成立）：

    1 梯子插件在不在      → 不在就只能直连
    2 梯子开没开          → 没开就顺手要一张票让它开
    3 代理端口通不通      → 通不通决定是"内核没起来"还是"节点问题"
    4 能不能出网          → 出不去就是机场节点/订阅的问题
    5 连不连得上 NovelAI  → 能出网但连不上，通常是节点地区被墙
    6 Token 认不认        → 到这一步才轮得到 Token 的问题
    7 订阅额度            → Token 有效但可能过期/没 Anlas
"""

import asyncio
import base64
import io
import json
import os
import re
import socket
import time
from pathlib import Path
from typing import Optional

from astrbot.api import logger

from .ladder_client import get_status as ladder_status, ladder as ladder_lease

LOG = "[NovelAI-WebUI]"

# 出网探测用的轻量端点：返回 204 空响应，体积最小，不依赖任何被墙的服务
CONNECTIVITY_URL = "http://cp.cloudflare.com/generate_204"
NOVELAI_PROBE_URL = "https://api.novelai.net/user/subscription"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\r\n\t]')

HISTORY_MAX = 200


# ══════════════════════════════════════════════════════════════════
# 生图记录
# ══════════════════════════════════════════════════════════════════

def history_path(data_dir: Path) -> Path:
    return data_dir / "history.json"


def load_history(data_dir: Path) -> list:
    try:
        p = history_path(data_dir)
        if p.exists():
            data = json.loads(p.read_text("utf-8"))
            return data if isinstance(data, list) else []
    except Exception:
        pass
    return []


def append_history(data_dir: Path, entry: dict):
    """记一条生图记录。成功和失败都记——失败记录才是排查时最有用的东西。"""
    try:
        hist = load_history(data_dir)
        hist.append(entry)
        if len(hist) > HISTORY_MAX:
            hist = hist[-HISTORY_MAX:]
        p = history_path(data_dir)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(hist, ensure_ascii=False, indent=2), "utf-8")
        os.replace(tmp, p)
    except Exception as e:
        logger.warning(f"{LOG} 写生图记录失败: {e}")


# ══════════════════════════════════════════════════════════════════
# 缩略图
# ══════════════════════════════════════════════════════════════════

def thumb_data_url(path: str, box: int = 96) -> Optional[str]:
    """生成 data:image/png;base64 缩略图给页面 <img> 用。

    故意压到很小（默认 96px）：控制台是像素风，小图放大后本来就该是糊的、有颗粒感，
    正好和界面风格一致，同时页面加载也快。
    """
    try:
        if not path or not os.path.isfile(path):
            return None
        from PIL import Image as PILImage
        with PILImage.open(path) as im:
            if getattr(im, "is_animated", False):
                im.seek(0)
            im = im.convert("RGB")
            im.thumbnail((box, box))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        # 没装 Pillow 或者图坏了：小图直接回原文件，大图放弃（页面会显示占位方块）
        try:
            if os.path.getsize(path) <= 200 * 1024:
                ext = os.path.splitext(path)[1].lower().lstrip(".")
                mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
                with open(path, "rb") as f:
                    return f"data:{mime};base64," + base64.b64encode(f.read()).decode("ascii")
        except Exception:
            pass
        return None


def safe_name(name: str) -> str:
    """把用户填的名字规范成一个能用 @名字 引用的标识。

    !! 必须去掉名字内部的空白 !! 聊天里引用的写法是 `@名字 其它提示词`，
    main.py 的 _resolve_appearance 是按空白切词取第一段当名字的
    （`text[1:].split(maxsplit=1)`）。所以名字里一旦有空格，
    "@主 角" 会被切成名字="主"、剩余="角"，永远匹配不到这个形象。
    与其让用户存下一个用不了的名字，不如在保存时就把空白去掉。
    """
    n = _UNSAFE_NAME.sub("", str(name or "").strip())
    n = re.sub(r"\s+", "", n)
    n = n.strip(". ")
    return n[:32]


# ══════════════════════════════════════════════════════════════════
# 连通性诊断
# ══════════════════════════════════════════════════════════════════

def _step(sid, label, ok=None, detail="", hint=""):
    """ok 四种取值：
       True   = 通过
       False  = **故障**，会被判定为整条链的断点
       "warn" = 提醒，但不算故障。典型场景是"没配代理"——机器本来就在墙外的话，
                直连完全没问题，不能因为没装梯子就报错，否则会盖掉真正的病因。
       None   = 跳过（前面已经断了，这一节测了也没意义）
    """
    return {"id": sid, "label": label, "ok": ok, "detail": detail, "hint": hint}


async def _tcp_open(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        fut = asyncio.open_connection(host, port)
        reader, writer = await asyncio.wait_for(fut, timeout=timeout)
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
        return True
    except Exception:
        return False


def _split_proxy(proxy_url: str):
    m = re.match(r"^\w+://(?:[^@/]*@)?([^:/]+):(\d+)", proxy_url or "")
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


async def run_diagnosis(plugin) -> dict:
    """跑完整条链。返回 {steps: [...], verdict: str, proxy: str|None}"""
    cfg = plugin.config
    steps = []
    explicit_proxy = (cfg.get("proxy") or "").strip()
    auto_ladder = bool(cfg.get("auto_ladder", True))
    proxy = explicit_proxy or None
    lease = None

    # ── 1 / 2：代理来源 ────────────────────────────────────────────
    if explicit_proxy:
        steps.append(_step("source", "代理来源", True,
                           f"用你在配置里手填的代理：{explicit_proxy}",
                           "手填代理优先于梯子插件。想改用梯子的话，把配置里的「代理地址」清空。"))
        steps.append(_step("ladder", "梯子插件", None, "手填了代理，这一步跳过"))
    else:
        st = ladder_status()
        if not st.get("installed"):
            # 注意用 warn 而不是 False：机器如果本来就在墙外，直连是完全正常的用法。
            # 标成故障会让它变成"第一个断点"，把后面真正的病因（比如 Token 错了）盖掉。
            steps.append(_step("source", "代理来源", "warn",
                               "没手填代理，也没找到梯子插件，这次按直连测",
                               "机器在墙外的话直连就够了，忽略这条。需要代理就装 "
                               "astrbot_plugin_ladder 并填订阅地址。"))
            steps.append(_step("ladder", "梯子插件", "warn", "未安装 / 从没启动过"))
        else:
            steps.append(_step("source", "代理来源", True, "走梯子插件"))
            if st.get("enabled"):
                proxy = st.get("proxy_url")
                steps.append(_step("ladder", "梯子插件", True,
                                   f"已开启，节点「{st.get('active_node')}」，代理 {proxy}"))
            elif auto_ladder:
                # 和真正画图时走的是同一条路径：写票 → 等就绪
                lease = ladder_lease("novelai_diag", ttl=120,
                                     timeout=float(cfg.get("ladder_wait_seconds", 45) or 45),
                                     reason="控制台连通性诊断")
                proxy = await lease.__aenter__()
                if proxy:
                    steps.append(_step("ladder", "梯子插件", True,
                                       f"原本是关的，已按需自动开启：{proxy}"))
                else:
                    steps.append(_step("ladder", "梯子插件", False,
                                       "请求自动开启后，等到超时都没就绪",
                                       "去 QQ 里发「梯子 状态」看看：如果显示「没有可用节点」，"
                                       "是订阅地址没填；如果内核显示「未运行」，多半是内核没下载成功。"))
            else:
                steps.append(_step("ladder", "梯子插件", False,
                                   "梯子当前是关闭状态，而「画图时自动开梯子」被关了",
                                   "要么把配置里的「画图时自动开梯子」打开，要么先手动发「梯子 开」。"))

    try:
        # ── 3：代理端口 ───────────────────────────────────────────
        if proxy:
            host, port = _split_proxy(proxy)
            if not host:
                steps.append(_step("port", "代理端口", False, f"代理地址格式看不懂：{proxy}",
                                   "格式应该像 http://127.0.0.1:7890"))
            elif await _tcp_open(host, port):
                steps.append(_step("port", "代理端口", True, f"{host}:{port} 能连上"))
            else:
                steps.append(_step("port", "代理端口", False, f"{host}:{port} 连不上",
                                   "代理程序没在监听这个端口。走梯子的话，发「梯子 状态」看内核是不是"
                                   "「未运行」；手填代理的话，确认那个代理软件开着、端口号没写错。"))
        else:
            steps.append(_step("port", "代理端口", None, "没有代理，按直连继续测"))

        port_ok = next((s for s in steps if s["id"] == "port"), {}).get("ok")
        if port_ok is False:
            for sid, label in (("net", "能否出网"), ("nai", "连接 NovelAI"),
                               ("token", "Token 验证"), ("sub", "订阅额度")):
                steps.append(_step(sid, label, None, "代理端口都没通，后面没法测"))
            return _finish(steps, proxy)

        # ── 4：出网 ───────────────────────────────────────────────
        try:
            import aiohttp
        except Exception as e:
            # 正常情况下 aiohttp 一定在（插件本身就靠它发请求），但万一环境缺了，
            # 也要变成"某一节失败 + 明确修法"，而不是让整个诊断接口 500
            steps.append(_step("net", "能否出网", False, f"导入 aiohttp 失败：{e}",
                               "插件依赖没装全。在 AstrBot 的插件依赖里补上 aiohttp，或者手动 "
                               "pip install aiohttp 后重载插件。"))
            for sid, label in (("nai", "连接 NovelAI"), ("token", "Token 验证"), ("sub", "订阅额度")):
                steps.append(_step(sid, label, None, "缺少 aiohttp，没法发请求"))
            return _finish(steps, proxy)

        timeout = aiohttp.ClientTimeout(total=12)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            try:
                async with sess.get(CONNECTIVITY_URL, proxy=proxy, allow_redirects=False) as r:
                    if r.status in (200, 204):
                        steps.append(_step("net", "能否出网", True,
                                           f"探测端点返回 {r.status}，网络通"))
                    else:
                        steps.append(_step("net", "能否出网", False,
                                           f"探测端点返回了意外状态 {r.status}",
                                           "可能被中间的网关/代理劫持了。"))
            except Exception as e:
                steps.append(_step("net", "能否出网", False, f"{type(e).__name__}: {e}",
                                   "代理端口通了但出不去网。走梯子的话八成是机场节点挂了或订阅过期，"
                                   "试「梯子 刷新订阅」，再不行换个节点。"))
                for sid, label in (("nai", "连接 NovelAI"), ("token", "Token 验证"), ("sub", "订阅额度")):
                    steps.append(_step(sid, label, None, "出不了网，后面没法测"))
                return _finish(steps, proxy)

            # ── 5：能不能连上 NovelAI（不带 Token，看它是否愿意握手）──
            # 期望拿到 401：说明请求真的到了 NovelAI 服务器，只是没带凭证。
            # 这一步专门把"网络到不了"和"Token 不对"这两类问题分开。
            try:
                async with sess.get(NOVELAI_PROBE_URL, proxy=proxy) as r:
                    if r.status in (401, 403):
                        steps.append(_step("nai", "连接 NovelAI", True,
                                           f"服务器有响应（{r.status}，因为这次故意没带 Token）"))
                    elif r.status == 200:
                        steps.append(_step("nai", "连接 NovelAI", True, "服务器有响应"))
                    else:
                        steps.append(_step("nai", "连接 NovelAI", True,
                                           f"服务器返回 {r.status}，至少网络是通的"))
            except Exception as e:
                steps.append(_step("nai", "连接 NovelAI", False, f"{type(e).__name__}: {e}",
                                   "能上网但连不到 NovelAI。常见原因是当前节点所在地区被 NovelAI 拒绝，"
                                   "或者节点不支持访问它。换一个节点（尤其换个国家）再试。"))
                for sid, label in (("token", "Token 验证"), ("sub", "订阅额度")):
                    steps.append(_step(sid, label, None, "连不上 NovelAI，后面没法测"))
                return _finish(steps, proxy)

            # ── 6 / 7：Token 和订阅 ───────────────────────────────
            token = (cfg.get("ai_token") or "").strip()
            if token.lower().startswith("bearer "):
                token = token[len("bearer "):].strip()
            raw_had_space = token != "".join(token.split())
            token = "".join(token.split())

            if not token:
                steps.append(_step("token", "Token 验证", False, "配置里没填 Token",
                                   "去 NovelAI 网页版拿 persistent token 填进插件配置的「NovelAI Token」。"))
                steps.append(_step("sub", "订阅额度", None, "没有 Token，测不了"))
                return _finish(steps, proxy)

            try:
                async with sess.get(NOVELAI_PROBE_URL, proxy=proxy,
                                    headers={"Authorization": f"Bearer {token}"}) as r:
                    body = await r.text()
                    if r.status == 200:
                        steps.append(_step("token", "Token 验证", True, "NovelAI 认这个 Token"))
                        try:
                            data = json.loads(body)
                            tier = data.get("tier")
                            active = data.get("active")
                            train = (data.get("trainingStepsLeft") or {})
                            fixed = train.get("fixedTrainingStepsLeft")
                            steps.append(_step(
                                "sub", "订阅额度",
                                bool(active),
                                f"订阅等级 tier={tier}，激活={active}"
                                + (f"，剩余 Anlas≈{fixed}" if fixed is not None else ""),
                                "" if active else "账号显示未激活，订阅可能过期了，续上就行。"))
                        except Exception:
                            steps.append(_step("sub", "订阅额度", True, "Token 有效，但账号信息解析失败"))
                    elif r.status in (401, 403):
                        hint = "Token 不被接受。检查是不是复制少了/多了字符。"
                        if raw_had_space:
                            hint = "Token 里原本带了空格或换行（插件已自动去掉后再试，依然被拒）。建议重新完整复制一次。"
                        steps.append(_step("token", "Token 验证", False,
                                           f"NovelAI 返回 {r.status}", hint))
                        steps.append(_step("sub", "订阅额度", None, "Token 没过，测不了"))
                    else:
                        steps.append(_step("token", "Token 验证", False,
                                           f"NovelAI 返回 {r.status}：{body[:160]}",
                                           "不是常见的认证错误，把这段状态码发出来更好排查。"))
                        steps.append(_step("sub", "订阅额度", None, "Token 没过，测不了"))
            except Exception as e:
                steps.append(_step("token", "Token 验证", False, f"{type(e).__name__}: {e}",
                                   "刚才还连得上，这一步却断了，可能是节点不稳定，重试一次看看。"))
                steps.append(_step("sub", "订阅额度", None, "Token 没过，测不了"))

        return _finish(steps, proxy)
    finally:
        # 诊断用的票一定要还，否则梯子会一直开着
        if lease is not None:
            try:
                await lease.__aexit__(None, None, None)
            except Exception:
                pass


def _finish(steps: list, proxy: Optional[str]) -> dict:
    # 只有 ok is False 才算断点。"warn" 是提醒，不参与断点判定——
    # 否则"没装梯子"这种可接受的状态会抢在真正的故障前面，误导排查方向。
    first_bad = next((s for s in steps if s["ok"] is False), None)
    if first_bad is None:
        verdict = "整条链都通了，现在应该能正常画图。"
        if not proxy:
            verdict += "（这次是直连，没有经过代理。）"
    else:
        verdict = f"断在「{first_bad['label']}」这一步。{first_bad.get('hint') or first_bad.get('detail') or ''}"
    return {"steps": steps, "verdict": verdict, "proxy": proxy,
            "ok": first_bad is None, "at": time.time()}
