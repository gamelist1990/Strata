"""serve/runconfig.py - #564: the web page's Settings view of the run config (strata-<model>.json).

A short list of documented keys can be read and changed from Strata's own page (GET / POST /config).  Everything
else in the file - the keys setup writes, the network and security keys (host, api_key, cors_origins,
trusted_origins, allowed_hosts), the MCP servers and before_load (which run programs), sampling keys not listed
here - is kept as it is: a change touches only the keys it names (as setup run again keeps the user's keys, #629).
The earlier file is kept as strata-<model>.json.bak.  The server reads the config when it starts, so a change is
used from the next start on.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from strata_control import user_args
from strata_control import atomic as _atomic_mod

# (key, kind, help).  kind: "bool", "int>=0", "num>=0", ("enum", values), "names", or ("sampling", check) for a key
# of the "sampling" block, ("arg", flag) for an engine option kept in "args".
EDITABLE = [
    ("sampling.temperature", ("sampling", "num>=0"),
     "Default temperature for requests that send none (0 = greedy; without it the model card's: 1.0 thinking, 0.7 not)"),
    ("sampling.thinking_temperature", ("sampling", "num>=0"),
     "Default thinking-phase temperature for requests that send none"),
    ("sampling.top_p", ("sampling", "0<x<=1"), "Default top_p for requests that send none"),
    ("sampling.top_k", ("sampling", "1..64"), "Default top_k for requests that send none (1-64)"),
    ("sampling.min_p", ("sampling", "0<=x<=1"), "Default min_p for requests that send none"),
    ("reasoning_budget_tokens", "int>=0", "Cap the thinking of every request at this many tokens (0 or empty: no cap)"),
    ("fit_max_tokens", "bool", "Shorten a max_tokens that does not fit the context (on by default); off: answer 400 like llama.cpp"),
    ("anthropic_thinking", ("enum", ["model", "on_request"]),
     "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"),
    ("effort_position", ("enum", ["start", "end"]),
     "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)"),
    ("slot_cache_mib", "int>=0", "Inkling-2-Mini: MiB of RAM that keep a conversation the engine would overwrite (a title, a summary) and put it back; 0 or empty: off"),
    ("conversation_cache_gb", "num>=0", "Inkling-2-Mini (CUDA): GB of disk that keep conversations across a slot overwrite or an engine restart (default 8; 0: off)"),
    ("aliases", "names", "Other model names the server lists and answers to (comma-separated)"),
    ("idle_unload_s", "num>=0", "Unload the model after this many seconds without requests (0 or empty: never)"),
    ("mtp", "bool", "Draft layer (MTP): off starts the engine without it (about 1 GB less graphics memory, slower words per second); "
                    "empty or on: as installed"),
    ("lazy_load", "bool", "Start without loading the model; the first request loads it (text only)"),
    ("engine_silence_s", "num>=0", "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"),
    ("api_monitor", "bool", "Keep the last 100 requests' prompts and answers in memory for /api-monitor"),
    ("open_browser", "bool", "Open the chat page in the browser when the model is ready"),
    ("vram_reserve_mib", ("arg", "--vram-reserve-mib"),
     "VRAM in MiB the engine leaves free for other programs (engine default 700)"),
]
SPEC = {k: kind for k, kind, _ in EDITABLE}

# Keys stored inside the active model entry when a multi-model run config ("models" + "active_model") is used.
_MODEL_SCOPED_KEYS = frozenset({
    "sampling.temperature",
    "sampling.thinking_temperature",
    "sampling.top_p",
    "sampling.top_k",
    "sampling.min_p",
    "reasoning_budget_tokens",
    "fit_max_tokens",
    "anthropic_thinking",
    "effort_position",
    "mtp",
    "vram_reserve_mib",
})

# Localized model-specific field labels (used when a model profile is active).
_JA_HELP = {
    "sampling.temperature": "通常出力の Temperature（0 = 決定的 / 低いほど正確・高いほど多様）",
    "sampling.thinking_temperature": "思考(Thinking)フェーズの Temperature（推論探索の広さ）",
    "sampling.top_p": "Top-P（累積確率フィルタ・推奨 0.90〜0.95）",
    "sampling.top_k": "Top-K（候補トークン数 1〜64・推奨 20）",
    "sampling.min_p": "Min-P（低確率トークン除外・空欄でデフォルト）",
    "reasoning_budget_tokens": "思考トークン上限（0 または空欄 = 無制限・小さくすると応答高速化）",
    "anthropic_thinking": "Anthropic API の思考動作（model = モデル既定 / on_request = 指定時のみ）",
    "effort_position": "Reasoning Effort 挿入位置（end にすると変更時も KV キャッシュ維持）",
    "fit_max_tokens": "max_tokens 自動調整（コンテキスト超過時に自動短縮・off で 400 エラー）",
    "vram_reserve_mib": "VRAM 予約領域 MiB（速度最適値 768・増やすとエキスパートキャッシュ枠が減少）",
    "engine_silence_s": "無応答タイムアウト秒（既定 300 秒 / 0 = 待機無制限）",
    "api_monitor": "API Monitor 履歴保持（直近 100 リクエストをメモリ保存）",
    "aliases": "クライアント向けモデル別名（カンマ区切り）",
    "idle_unload_s": "アイドル自動アンロード秒（0 または空欄 = 常駐維持）",
    "open_browser": "起動時にブラウザでチャット画面を自動で開く",
}

MODEL_PROFILES = {
    "qwen4-35b-a3b": {
        "badge": "速度最適化ロック済み",
        "summary": "Prefill Combo (RTX+780M+AVX512 · 1,450+ t/s) · DFlash2+UBTree (conf 0.25 / chain 8 / suffix 2) · 256K Elastic KV · SSD退避 8GB — 下記の好み設定を変更しても高速化は維持されます",
        "keys": [
            "sampling.temperature",
            "sampling.thinking_temperature",
            "sampling.top_p",
            "sampling.top_k",
            "sampling.min_p",
            "reasoning_budget_tokens",
            "anthropic_thinking",
            "effort_position",
            "fit_max_tokens",
            "vram_reserve_mib",
            "engine_silence_s",
            "api_monitor",
        ],
        "presets": [
            {
                "id": "balanced",
                "label": "バランス最適 (推奨)",
                "desc": "Qwen4 推奨の品質と速度バランス（Think 0.9 → 出力 0.6 · VRAM予約 768 MiB）",
                "values": {
                    "sampling.temperature": 0.6,
                    "sampling.thinking_temperature": 0.9,
                    "sampling.top_p": 0.95,
                    "sampling.top_k": 20,
                    "sampling.min_p": None,
                    "reasoning_budget_tokens": None,
                    "vram_reserve_mib": 768,
                },
            },
            {
                "id": "coding",
                "label": "コーディング精密",
                "desc": "パッチ生成・ツール呼び出し向け低温度設定（出力 0.25 / Think 0.6）",
                "values": {
                    "sampling.temperature": 0.25,
                    "sampling.thinking_temperature": 0.6,
                    "sampling.top_p": 0.9,
                    "sampling.top_k": 20,
                    "sampling.min_p": 0.05,
                    "reasoning_budget_tokens": None,
                    "vram_reserve_mib": 768,
                },
            },
            {
                "id": "fast",
                "label": "高速応答 (思考制限)",
                "desc": "思考長を 2,048 tok に制限して応答待ち時間を短縮",
                "values": {
                    "sampling.temperature": 0.6,
                    "sampling.thinking_temperature": 0.8,
                    "sampling.top_p": 0.95,
                    "sampling.top_k": 20,
                    "sampling.min_p": None,
                    "reasoning_budget_tokens": 2048,
                    "vram_reserve_mib": 768,
                },
            },
        ],
    },
    "nanbeige-4.3-3b": {
        "badge": "速度最適化ロック済み",
        "summary": "Strata Native CUDA · Native Loop (22L×2) · 64K×2並列 · Q6_K + DFlash2 + 3階層KV — 下記の好み設定を変更しても高速化は維持されます",
        "keys": [
            "sampling.temperature",
            "sampling.thinking_temperature",
            "sampling.top_p",
            "sampling.top_k",
            "sampling.min_p",
            "reasoning_budget_tokens",
            "anthropic_thinking",
            "effort_position",
            "fit_max_tokens",
            "engine_silence_s",
            "api_monitor",
        ],
        "presets": [
            {
                "id": "balanced",
                "label": "バランス最適 (推奨)",
                "desc": "Nanbeige 4.3-3B 推奨（Think 0.9 → 出力 0.6 · Top-K 20）",
                "values": {
                    "sampling.temperature": 0.6,
                    "sampling.thinking_temperature": 0.9,
                    "sampling.top_p": 0.95,
                    "sampling.top_k": 20,
                    "sampling.min_p": None,
                    "reasoning_budget_tokens": None,
                },
            },
            {
                "id": "coding",
                "label": "コーディング精密",
                "desc": "コード生成・厳密応答向け（出力 0.25 / Think 0.6）",
                "values": {
                    "sampling.temperature": 0.25,
                    "sampling.thinking_temperature": 0.6,
                    "sampling.top_p": 0.9,
                    "sampling.top_k": 20,
                    "sampling.min_p": None,
                    "reasoning_budget_tokens": None,
                },
            },
            {
                "id": "fast",
                "label": "高速応答 (思考制限)",
                "desc": "思考長を 1,024 tok に制限して軽快に応答",
                "values": {
                    "sampling.temperature": 0.6,
                    "sampling.thinking_temperature": 0.8,
                    "sampling.top_p": 0.95,
                    "sampling.top_k": 20,
                    "sampling.min_p": None,
                    "reasoning_budget_tokens": 1024,
                },
            },
        ],
    },
    "nvidia-nemotron-3.5-bolt-e4b": {
        "badge": "速度最適化ロック済み",
        "summary": "Strata Native CUDA · Apex V3 Q4_0 · 64K×2並列 · Prefix WMMA + 512MB Prefix Cache — 下記の好み設定を変更しても高速化は維持されます",
        "keys": [
            "sampling.temperature",
            "sampling.top_p",
            "sampling.top_k",
            "sampling.min_p",
            "reasoning_budget_tokens",
            "anthropic_thinking",
            "effort_position",
            "fit_max_tokens",
            "engine_silence_s",
            "api_monitor",
        ],
        "presets": [
            {
                "id": "balanced",
                "label": "バランス最適 (推奨)",
                "desc": "Nemotron Bolt E4B 既定（Temperature 1.0 · Top-P 0.95）",
                "values": {
                    "sampling.temperature": 1.0,
                    "sampling.top_p": 0.95,
                    "sampling.top_k": None,
                    "sampling.min_p": None,
                    "reasoning_budget_tokens": None,
                },
            },
            {
                "id": "coding",
                "label": "コーディング精密",
                "desc": "決定性重視のコード・ツール出力向け（Temperature 0.3）",
                "values": {
                    "sampling.temperature": 0.3,
                    "sampling.top_p": 0.9,
                    "sampling.top_k": 20,
                    "sampling.min_p": None,
                    "reasoning_budget_tokens": None,
                },
            },
            {
                "id": "fast",
                "label": "高速応答 (思考制限)",
                "desc": "思考長を 1,024 tok に制限して高速応答",
                "values": {
                    "sampling.temperature": 0.7,
                    "sampling.top_p": 0.95,
                    "sampling.top_k": None,
                    "sampling.min_p": None,
                    "reasoning_budget_tokens": 1024,
                },
            },
        ],
    },
}


def _active_model(cfg: dict) -> dict | None:
    models = cfg.get("models")
    active_id = cfg.get("active_model")
    if isinstance(models, list) and isinstance(active_id, str) and active_id:
        for m in models:
            if isinstance(m, dict) and m.get("id") == active_id:
                return m
    return None


def _target_for_key(cfg: dict, key: str) -> dict:
    if key in _MODEL_SCOPED_KEYS:
        m = _active_model(cfg)
        if m is not None:
            return m
    return cfg


def _arg(cfg: dict, flag: str):
    a = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    if flag in a[:-1]:
        v = str(a[a.index(flag) + 1])
        return int(v) if v.isdigit() else v
    return None


def value_of(cfg: dict, key: str):
    target = _target_for_key(cfg, key)
    kind = SPEC[key]
    if isinstance(kind, tuple) and kind[0] == "sampling":
        s = target.get("sampling")
        return s.get(key.split(".", 1)[1]) if isinstance(s, dict) else None
    if isinstance(kind, tuple) and kind[0] == "arg":
        return _arg(target, kind[1])
    v = target.get(key)
    if v is None and target is not cfg:
        return cfg.get(key)
    return v


def _profile_for(cfg: dict) -> dict | None:
    m = _active_model(cfg)
    if m is None:
        return None
    mid = str(m.get("id") or "")
    prof = MODEL_PROFILES.get(mid)
    if prof is None:
        prof = {
            "badge": "速度最適化ロック済み",
            "summary": str(m.get("description") or "モデル固有の最適化パラメータを維持したまま好みを調整できます"),
            "keys": [
                "sampling.temperature", "sampling.top_p", "sampling.top_k", "sampling.min_p",
                "reasoning_budget_tokens", "anthropic_thinking", "effort_position",
                "fit_max_tokens", "engine_silence_s", "api_monitor",
            ],
            "presets": [],
        }
    return {
        "model_id": mid,
        "model_name": str(m.get("model_name") or mid),
        "label": str(m.get("label") or m.get("model_name") or mid),
        "context": m.get("context"),
        "parallel": m.get("parallel"),
        "badge": prof["badge"],
        "summary": prof["summary"],
        "keys": prof["keys"],
        "presets": prof["presets"],
    }


def view(cfg: dict, path: str | Path) -> dict:
    """GET /config: the editable keys with their values (None: not set, the default applies)."""
    profile = _profile_for(cfg)
    editable_map = {k: (kind, help_) for k, kind, help_ in EDITABLE}
    key_order = profile["keys"] if profile is not None else [k for k, _, _ in EDITABLE]
    out = []
    for key in key_order:
        if key not in editable_map:
            continue
        kind, default_help = editable_map[key]
        k = kind[0] if isinstance(kind, tuple) else kind
        help_text = _JA_HELP.get(key, default_help) if profile is not None else default_help
        out.append({"key": key, "value": value_of(cfg, key), "help": help_text,
                    "kind": "number" if k in ("sampling", "arg", "int>=0", "num>=0") else k,
                    **({"choices": kind[1]} if k == "enum" else {})})
    res = {"file": Path(path).name, "keys": out,
           "note": "Saved to the run config; used from the next start of the model."}
    if profile is not None:
        res["model"] = {
            "id": profile["model_id"],
            "name": profile["model_name"],
            "label": profile["label"],
            "context": profile["context"],
            "parallel": profile["parallel"],
            "badge": profile["badge"],
            "summary": profile["summary"],
        }
        res["presets"] = profile["presets"]
    return res


def _number(key, v, whole=False, lo=0.0, hi=None, lo_open=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (whole and v != int(v)) or \
            (v <= lo if lo_open else v < lo) or (hi is not None and v > hi):
        rng = f"{'more than' if lo_open else 'at least'} {lo:g}" + (f" and at most {hi:g}" if hi is not None else "")
        raise ValueError(f"{key}: expected a {'whole ' if whole else ''}number, {rng}, not {v!r}")
    return int(v) if whole else v


def check(key: str, v, cfg: dict):
    """The value to store for `key`, or a ValueError naming what is expected.  None removes the key (its default)."""
    if key not in SPEC:
        raise ValueError(f"{key!r} cannot be changed here (only the keys the Settings view lists)")
    if v is None:
        return None
    kind = SPEC[key]
    k = kind[0] if isinstance(kind, tuple) else kind
    if k == "bool":
        if not isinstance(v, bool):
            raise ValueError(f"{key}: expected true or false, not {v!r}")
        if key == "lazy_load" and v and (cfg.get("vision") or (_active_model(cfg) or {}).get("vision")):
            raise ValueError("lazy_load: lazy loading is text-only, and this model reads images (\"vision\")")
        return v
    if k == "enum":
        if v not in kind[1]:
            raise ValueError(f"{key}: expected one of {', '.join(kind[1])}, not {v!r}")
        return v
    if k == "names":
        if isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() and len(x) <= 128 for x in v):
            raise ValueError(f"{key}: expected a list of model names, not {v!r}")
        return v or None
    if k == "int>=0":
        return _number(key, v, whole=True)
    if k == "num>=0":
        return _number(key, v)
    if k == "arg":
        return _number(key, v, whole=True)
    rule = kind[1]                                     # a sampling key: the server's own rules
    if rule == "num>=0":
        return float(_number(key, v))
    if rule == "0<x<=1":
        return float(_number(key, v, hi=1, lo_open=True))
    if rule == "0<=x<=1":
        return float(_number(key, v, hi=1))
    return _number(key, v, whole=True, lo=1, hi=64)


def apply(cfg: dict, changes: dict) -> tuple[dict, list[str]]:
    """The config with `changes` ({key: value or None}) made, and the keys that changed.  Every value is checked
    first, so a request with one bad value changes nothing (ValueError)."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError('send {"set": {"<key>": <value or null>, ...}}')
    checked = {k: check(k, v, cfg) for k, v in changes.items()}
    new = json.loads(json.dumps(cfg))                  # a deep copy: the caller's dict is left alone
    changed = []
    for key, v in checked.items():
        if value_of(new, key) == v:
            continue
        target = _target_for_key(new, key)
        kind = SPEC[key]
        if isinstance(kind, tuple) and kind[0] == "sampling":
            s = dict(target.get("sampling") or {}) if isinstance(target.get("sampling"), dict) else {}
            sub = key.split(".", 1)[1]
            if v is None:
                s.pop(sub, None)
            else:
                s[sub] = v
            if s:
                target["sampling"] = s
            else:
                target.pop("sampling", None)
        elif isinstance(kind, tuple) and kind[0] == "arg":
            a = list(target.get("args") or [])
            flag = kind[1]
            if flag in a[:-1]:
                i = a.index(flag)
                if v is None:
                    del a[i:i + 2]
                else:
                    a[i + 1] = str(v)
            elif v is not None:
                a += [flag, str(v)]
            target["args"] = a
            mine = user_args.set_flag(user_args.capture(target), flag, v)   # a value set here is the person's: it survives setup and the app
            if mine:
                target[user_args.USER_KEY] = mine
            else:
                target.pop(user_args.USER_KEY, None)
            if user_args.WRITTEN_KEY in target:
                target[user_args.WRITTEN_KEY] = list(a)
        elif v is None:
            target.pop(key, None)
            if target is not new:
                new.pop(key, None)
        else:
            target[key] = v
        changed.append(key)
    return new, changed


def save(path: str | Path, cfg: dict) -> Path:
    """The config written whole (a temporary file moved over the old one), the earlier one kept as <name>.bak."""
    path = Path(path)
    bak = path.with_name(path.name + ".bak")
    shutil.copyfile(path, bak)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    _atomic_mod.replace(tmp, path)
    return bak


def load(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{Path(path).name} is not a JSON object")
    return cfg
