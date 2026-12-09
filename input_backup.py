"""入力内容のバックアップ（テキストファイルへの書き出し・読み込み）。

AIのエラーなどで生成できなかったときに入力をやり直さなくて済むよう、画面の入力内容を
テキストファイルに保存し、あとでサイドバーから読み込めるようにする。
ファイルの中身は、先頭の注意書き（# で始まる行）＋JSON。
Streamlit に依存しない処理だけをここに置き、テストしやすくしている。
"""

import datetime
import json
from typing import Dict, Mapping, Optional, Tuple

BACKUP_FORMAT = "judo-karte-input-backup"
BACKUP_FORMAT_VERSION = 1

# モードごとの入力欄キーの先頭文字列と、画面での名前
MODE_PREFIXES = {"new": "new_", "plan": "plan_"}
MODE_NAMES = {"new": "新患カルテ", "plan": "計画書"}

# 保存しない（読み込みでも上書きしない）キー：生成結果やボタンなど入力ではないもの
_EXCLUDED_SUFFIXES = ("_result", "_generate", "_clear", "_backup_download")
_MAX_TEXT_LENGTH = 20000


def is_backup_target_key(key: str, mode: str) -> bool:
    """そのモードの保存対象にする session_state のキーか（APIキーやモデル設定は対象外）。"""
    key = str(key)
    prefix = MODE_PREFIXES.get(mode)
    return bool(prefix) and key.startswith(prefix) and not key.endswith(_EXCLUDED_SUFFIXES)


def _encode(value) -> Optional[dict]:
    """JSONにできる形へ変換する。対象外の型は None（保存しない）。"""
    if value is None or isinstance(value, (bool, int, float)):
        return {"v": value}
    if isinstance(value, str):
        return {"v": value[:_MAX_TEXT_LENGTH]}
    if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        return {"date": value.isoformat()}
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return {"list": list(value)}
    return None


def _decode(encoded):
    """_encode の逆変換。形式が正しくなければ ValueError。"""
    if not isinstance(encoded, dict) or len(encoded) != 1:
        raise ValueError("値の形式が正しくありません。")
    kind, value = next(iter(encoded.items()))
    if kind == "v" and (value is None or isinstance(value, (bool, int, float, str))):
        return value
    if kind == "date" and isinstance(value, str):
        return datetime.date.fromisoformat(value)
    if kind == "list" and isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise ValueError("値の形式が正しくありません。")


def build_backup_text(state: Mapping, mode: str, exported_at: datetime.datetime) -> str:
    """今の入力内容（指定モードの分だけ）をバックアップ用テキストにする。"""
    values = {}
    for key in sorted(str(k) for k in state.keys()):
        if not is_backup_target_key(key, mode):
            continue
        encoded = _encode(state[key])
        if encoded is not None:
            values[key] = encoded
    payload = {
        "format": BACKUP_FORMAT,
        "format_version": BACKUP_FORMAT_VERSION,
        "mode": mode,
        "exported_at": exported_at.strftime("%Y-%m-%d %H:%M"),
        "values": values,
    }
    header = (
        f"# 柔道整復師カルテAIアシスタント 入力内容バックアップ（{MODE_NAMES[mode]}）\n"
        f"# 作成日時：{payload['exported_at']}\n"
        "# 読み込み方法：アプリのサイドバー「保存した入力内容を読み込む」からこのファイルを選んでください。\n"
        "# ※患者さんの評価内容が含まれます。院内のPCにだけ保存し、使い終わったら削除してください。\n"
        "# ※この下の行は編集しないでください（読み込めなくなります）。\n"
    )
    return header + json.dumps(payload, ensure_ascii=False, indent=1)


def parse_backup_text(text: str) -> Tuple[str, Dict[str, object]]:
    """バックアップ用テキストを読み、(モード, 入力内容) を返す。読めなければ日本語の ValueError。"""
    body = "\n".join(line for line in str(text).splitlines() if not line.lstrip().startswith("#"))
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as error:
        raise ValueError("ファイルの中身を読み取れませんでした。このアプリで保存したファイルか確認してください。") from error
    if not isinstance(payload, dict) or payload.get("format") != BACKUP_FORMAT:
        raise ValueError("このアプリの入力バックアップファイルではありません。")
    if payload.get("format_version") != BACKUP_FORMAT_VERSION:
        raise ValueError("対応していない形式のバックアップファイルです。アプリを最新にしてからお試しください。")
    mode = payload.get("mode")
    if mode not in MODE_PREFIXES:
        raise ValueError("どの画面の入力か判別できませんでした。")
    raw_values = payload.get("values")
    if not isinstance(raw_values, dict):
        raise ValueError("入力内容が見つかりませんでした。")
    values = {}
    for key, encoded in raw_values.items():
        if not isinstance(key, str) or not is_backup_target_key(key, mode):
            continue  # 別モードのキーや入力以外のキーは読み込まない
        try:
            values[key] = _decode(encoded)
        except ValueError:
            continue  # 壊れた項目だけ飛ばす
    return mode, values


def build_backup_file_name(mode: str, exported_at: datetime.datetime) -> str:
    """バックアップのファイル名（患者情報は含めない）。"""
    return f"入力バックアップ_{MODE_NAMES[mode]}_{exported_at.strftime('%Y%m%d_%H%M')}.txt"


def build_reset_value(current_value, today: datetime.date):
    """初期値がわからない入力欄を空に戻すときの値（型に合わせる）。"""
    if isinstance(current_value, bool):
        return False
    if isinstance(current_value, str):
        return ""
    if isinstance(current_value, (list, tuple)):
        return []
    if isinstance(current_value, datetime.date):
        return today
    return current_value  # 数値（NRSなど）は選択肢にない値を入れないよう、そのままにする
