# -*- coding: utf-8 -*-
"""
ladder_client
=============
给**任何**插件用的梯子客户端。整个文件零依赖（只用标准库），
直接复制到你的插件目录里 `from .ladder_client import ladder` 就能用，
不需要 import 梯子插件本体，梯子插件没装也不会报错。

它解决两件事：

1. **查代理** —— 梯子现在开着吗？代理地址是什么？
2. **要代理** —— 我需要梯子，请帮我打开；我用完了，可以关了。

第 2 件事靠「请求票」实现：往 `data/ladder_proxy/requests/<你的名字>.json`
写一个文件，梯子插件轮询这个目录，有人要票就开、票都没了就关。
票带 ttl（生存时间），所以哪怕你的插件崩了、没来得及删票，
过一会儿也会自动过期，梯子不会一直开着烧流量。

典型用法（推荐，用 async with，异常也保证释放）::

    from .ladder_client import ladder

    async with ladder("novelai", ttl=300) as proxy:
        if proxy:
            # proxy 形如 "http://127.0.0.1:7890"
            async with session.post(url, proxy=proxy) as r:
                ...
        else:
            # 梯子没装 / 开不起来，自己决定是照常直连还是报错
            ...

只查不开::

    from .ladder_client import get_proxy, get_playwright_proxy
    p = get_proxy()                    # None 表示梯子没开
    pw = get_playwright_proxy()        # {"server": "..."}，直接喂给 playwright

浏览器场景::

    async with ladder("browser", ttl=600) as _:
        pw = get_playwright_proxy()
        browser = await pw_api.chromium.launch(proxy=pw)   # pw 为 None 时就是不用代理
"""

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Optional

# 注意：这里刻意用相对路径，和梯子插件本体保持完全一致（它写的也是 data/ladder_proxy）。
# AstrBot 的工作目录就是项目根目录，所以两边指向同一个地方。
# 如果你把 AstrBot 的启动目录改过，用环境变量 LADDER_DIR 覆盖即可。
LADDER_DIR = Path(os.environ.get("LADDER_DIR") or "data/ladder_proxy")
STATE_PATH = LADDER_DIR / "state.json"
REQUEST_DIR = LADDER_DIR / "requests"

_SAFE_WHO = re.compile(r"[^\w\-]+")

# state.json 读取缓存：按 mtime 判断，避免高频调用时反复读盘
_cache = {"mtime": None, "data": None}


def _safe_who(who: str) -> str:
    """把调用方名字变成安全的文件名。"""
    return _SAFE_WHO.sub("_", str(who or "unknown")).strip("_")[:48] or "unknown"


def _read_state() -> dict:
    try:
        mtime = STATE_PATH.stat().st_mtime
    except OSError:
        return {}
    try:
        if _cache["mtime"] != mtime:
            with open(STATE_PATH, "r", encoding="utf-8") as f:
                _cache["data"] = json.load(f)
            _cache["mtime"] = mtime
        return _cache["data"] or {}
    except Exception:
        # 状态文件正在被写、或者内容坏了：这次就当"没开"，下次再读
        return {}


def is_installed() -> bool:
    """梯子插件装了没（看有没有它的数据目录）。"""
    return LADDER_DIR.is_dir()


def get_proxy() -> Optional[str]:
    """当前生效的 http 代理地址，梯子没开/没装时返回 None。"""
    st = _read_state()
    return st.get("proxy_url") or None if st.get("enabled") else None


def get_playwright_proxy() -> Optional[dict]:
    """Playwright 的 proxy 参数（{"server": "..."}），梯子没开时返回 None。"""
    st = _read_state()
    if not st.get("enabled"):
        return None
    pw = st.get("playwright_proxy")
    if isinstance(pw, dict) and pw.get("server"):
        return pw
    url = st.get("proxy_url")
    return {"server": url} if url else None


def get_status() -> dict:
    """完整状态，调试/展示用。"""
    st = _read_state()
    return {
        "installed": is_installed(),
        "enabled": bool(st.get("enabled")),
        "proxy_url": st.get("proxy_url"),
        "active_node": st.get("active_node"),
        "updated_by": st.get("updated_by"),
    }


# ============================================================
# 请求票
# ============================================================

def request_proxy(who: str, ttl: int = 300, reason: str = "") -> bool:
    """写一张票，告诉梯子插件"我要用代理"。

    ttl 是这张票的生存时间（秒）。到期后梯子插件会自动把它当作废票清掉，
    所以就算你的插件中途崩了，梯子也不会永远开着。
    长任务记得中途调用 renew() 续期，或者一开始就把 ttl 给足。

    返回是否写成功。梯子插件没装时返回 False（调用方应当照常直连）。
    """
    if not is_installed():
        return False
    try:
        REQUEST_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "who": str(who), "want": True,
            "ttl": max(10, int(ttl or 300)),
            "at": time.time(),
            "reason": str(reason or "")[:200],
        }
        path = REQUEST_DIR / f"{_safe_who(who)}.json"
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def renew(who: str, ttl: int = 300, reason: str = "") -> bool:
    """给已有的票续期。长任务（比如批量生图）每隔一段时间调一次。"""
    return request_proxy(who, ttl=ttl, reason=reason)


def release(who: str) -> None:
    """撕掉自己的票。所有票都没了之后，梯子插件会自动关闭代理。"""
    try:
        (REQUEST_DIR / f"{_safe_who(who)}.json").unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


async def wait_ready(timeout: float = 45.0, interval: float = 0.7) -> Optional[str]:
    """等梯子真正开起来，返回代理地址；超时返回 None。

    首次启动要下载 mihomo 内核，可能要十几秒，所以默认给了 45 秒。
    """
    deadline = time.monotonic() + max(1.0, timeout)
    while time.monotonic() < deadline:
        p = get_proxy()
        if p:
            return p
        await asyncio.sleep(interval)
    return get_proxy()


async def acquire(who: str, ttl: int = 300, timeout: float = 45.0,
                  reason: str = "") -> Optional[str]:
    """要票 + 等就绪，一步到位。返回代理地址，拿不到返回 None。

    已经开着的话立刻返回，不用等。
    """
    ready = get_proxy()
    if not request_proxy(who, ttl=ttl, reason=reason):
        return ready          # 梯子没装：如果本来开着（不太可能）就用，否则 None
    if ready:
        return ready
    return await wait_ready(timeout=timeout)


class ladder:
    """异步上下文管理器：进去自动要票并等就绪，出来自动撕票（异常也会撕）。

        async with ladder("novelai", ttl=300) as proxy:
            ...
    """

    def __init__(self, who: str, ttl: int = 300, timeout: float = 45.0,
                 reason: str = "", release_on_exit: bool = True):
        self.who = who
        self.ttl = ttl
        self.timeout = timeout
        self.reason = reason
        self.release_on_exit = release_on_exit
        self.proxy: Optional[str] = None

    async def __aenter__(self) -> Optional[str]:
        self.proxy = await acquire(self.who, ttl=self.ttl,
                                   timeout=self.timeout, reason=self.reason)
        return self.proxy

    async def __aexit__(self, exc_type, exc, tb):
        if self.release_on_exit:
            release(self.who)
        return False          # 不吞异常
