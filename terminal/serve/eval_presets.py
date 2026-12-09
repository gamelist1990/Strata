"""Persistent JSON-only question presets, with declarative scoring."""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import threading

BUILTIN = {"id": "builtin", "name": "標準50問", "count": 50, "builtin": True}
MAX_BYTES = 1024 * 1024
MAX_QUESTIONS = 100
MAX_SETS = 24
CATEGORY_IDS = {"math", "knowledge", "agent", "long_context", "code"}
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
KEY_RE = re.compile(r"[0-9a-f]{64}")
TEMPLATE = {
    "version": 1,
    "name": "カスタム評価セット",
    "questions": [
        {"id": "math_01", "category": "math", "difficulty": "Easy", "title": "整数の計算",
         "prompt": "17 × 19 は？ 最後に ANSWER: 数値 と書いてください。", "grader": "exact_int", "expected": 323},
        {"id": "know_01", "category": "knowledge", "difficulty": "Easy", "title": "CUDAのワープ",
         "prompt": "CUDAの1ワープは何スレッド？ A) 16 B) 32 C) 64 D) 128。最後に ANSWER: A/B/C/D の形式で答えてください。",
         "grader": "choice", "expected": "B"},
        {"id": "copy_01", "category": "long_context", "difficulty": "Easy", "title": "文字列の転記",
         "prompt": "識別子 ax7k29 をそのまま、最後に ANSWER: 識別子 の形式で答えてください。",
         "grader": "exact_str", "expected": "ax7k29"},
    ],
}


GENERATOR_PROMPT = """Strata WebUIのベンチマークに読み込める評価問題セットを作ってください。

テーマ: ［ここを編集。例: CUDA・C++の基礎と応用］
問題数: ［例: 20問。1〜100問］
難度: ［例: Easy 25%、Medium 50%、Hard 25%］
言語: ［例: 日本語］

出力はUTF-8の有効なJSONオブジェクト1個だけにしてください。Markdownのコードフェンス、コメント、説明、末尾カンマは不要です。合計1 MiB以下にしてください。

形式:
{
  "version": 1,
  "name": "評価セット名",
  "questions": [
    {
      "id": "q_001",
      "category": "math",
      "difficulty": "Easy",
      "title": "整数の計算",
      "prompt": "17 × 19 は？ 最後に ANSWER: <整数> の形式で答えてください。",
      "grader": "exact_int",
      "expected": 323
    }
  ]
}

ルール:
- 各問題の id は英数字・ハイフン・下線のみで、セット内で重複させない。
- category は math / knowledge / agent / long_context / code のいずれか。category は分類用で、ツールやコードは実行されない。
- grader は exact_int（expected は整数）、choice（A〜Dの4択、expected は正解の文字1つ）、exact_str（expected は大文字小文字を含めて完全一致する短い文字列）のいずれか。
- 問題文には最後の行を ANSWER: <答え> にする指示を入れる。正解そのものや採点用データを問題文に混ぜない。
- 一意に解ける条件を明記する。バージョン、単位、丸め、行列の並び順などで解釈が割れる場合は前提を指定する。
- 正解を各問で独立に再検算し、選択肢が重複したり複数が正解になったりしていないか確認する。選択式の正解位置は偏らせない。
- 同じ問題の言い換えだけで数を稼がない。暗記だけでなく、条件を読み取って推論する問題も混ぜる。
- 上にないキーは追加しない。Python、シェル、テストコード、正規表現などを採点器として埋め込まない。
"""


def _str(v, label, size):
    if not isinstance(v, str) or not v.strip() or len(v) > size:
        raise ValueError(f"{label}: 1〜{size:,}文字の文字列が必要です。")
    return v.strip()


def normalize(payload):
    if not isinstance(payload, dict) or set(payload) - {"version", "name", "questions"}:
        raise ValueError("JSONは name と questions を持つオブジェクトにしてください。")
    version = payload.get("version", 1)
    if type(version) is not int or version != 1:
        raise ValueError("対応するJSONの version は 1 です。")
    name = _str(payload.get("name"), "セット名", 80)
    rows = payload.get("questions")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_QUESTIONS:
        raise ValueError("questions には1〜100問を入れてください。")
    seen = set()
    questions = []
    fields = {"id", "title", "category", "difficulty", "prompt", "grader", "expected"}
    for i, row in enumerate(rows, 1):
        where = f"{i}問目"
        if not isinstance(row, dict) or set(row) - fields:
            raise ValueError(f"{where}: 不明な項目があります。JSONテンプレートを確認してください。")
        qid = row.get("id", f"q_{i:03}")
        if not isinstance(qid, str) or not ID_RE.fullmatch(qid) or qid in seen:
            raise ValueError(f"{where}: id は英数字・ハイフン・下線で、セット内で重複できません。")
        seen.add(qid)
        category = row.get("category", "knowledge")
        if not isinstance(category, str) or category not in CATEGORY_IDS:
            raise ValueError(f"{where}: category は math / knowledge / agent / long_context / code のいずれかです。")
        grader = row.get("grader", "exact_str")
        exp = row.get("expected")
        if grader == "exact_int":
            if (type(exp) is not int or abs(exp) >= 10**64) and not (
                isinstance(exp, str) and re.fullmatch(r"-?[0-9]{1,64}", exp)
            ):
                raise ValueError(f"{where}: exact_int の expected には整数を指定してください。")
            exp = int(exp)
        elif grader == "choice":
            if not isinstance(exp, str) or exp.strip().upper() not in ("A", "B", "C", "D"):
                raise ValueError(f"{where}: choice の expected は A〜D のいずれかです。")
            exp = exp.strip().upper()
        elif grader == "exact_str":
            exp = _str(exp, where+" expected", 2048)
        else:
            raise ValueError(f"{where}: 採点は exact_int / choice / exact_str のみ対応です。")
        questions.append(dict(
            id=qid, title=_str(row.get("title", qid), where+" title", 160),
            difficulty=_str(row.get("difficulty", "Custom"), where+" difficulty", 24),
            category=category, prompt=_str(row.get("prompt"), where+" prompt", 65_536),
            grader=grader, expected=exp,
        ))
    data = {"version": 1, "name": name, "questions": questions}
    try:
        raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    except UnicodeError:
        raise ValueError("JSONは有効なUTF-8で保存してください。") from None
    if len(raw) > MAX_BYTES:
        raise ValueError("JSONは1 MiB以下にしてください。")
    return data, raw


class Presets:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.lock = threading.Lock()

    def _path(self, key):
        if not isinstance(key, str) or not KEY_RE.fullmatch(key):
            raise ValueError("無効な評価セットIDです。")
        return self.directory / (key + ".json")

    def _read(self, key):
        with self._path(key).open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != key:
            raise ValueError("評価セットの保存データが壊れています。")
        return normalize(json.loads(raw))[0]

    @staticmethod
    def _meta(key, data):
        return dict(id=key, name=data["name"], count=len(data["questions"]), builtin=False)

    def list(self):
        with self.lock:
            rows = []
            for path in sorted(self.directory.glob("*.json")):
                try:
                    data = self._read(path.stem)
                except (ValueError, OSError):
                    logging.getLogger(__name__).warning("Skipping invalid evaluation preset: %s", path.name)
                    continue
                rows.append(self._meta(path.stem, data))
            return [dict(BUILTIN), *sorted(rows, key=lambda row: (row["name"].casefold(), row["id"]))]

    def get(self, key):
        with self.lock:
            data = self._read(key)
        return self._meta(key, data), data["questions"]

    def add(self, payload):
        data, raw = normalize(payload)
        key = hashlib.sha256(raw).hexdigest()
        p = self._path(key)
        with self.lock:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not p.exists():
                if sum(1 for _ in self.directory.glob("*.json")) >= MAX_SETS:
                    raise ValueError("追加は最大24セットです。不要なセットを削除してください。")
                with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as f:
                    tmp = Path(f.name)
                    try:
                        f.write(raw)
                        f.flush()
                        os.fsync(f.fileno())
                        f.close()
                        os.replace(tmp, p)
                    finally:
                        tmp.unlink(missing_ok=True)
        return self._meta(key, data)

    def delete(self, key):
        if key == BUILTIN["id"]:
            raise ValueError("標準50問は削除できません。")
        with self.lock:
            self._path(key).unlink()


_state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
PRESETS = Presets(os.environ.get("STRATA_EVAL_PRESETS_DIR") or _state / "strata" / "eval-presets-v1")
