import datetime
from typing import Dict, List, Optional


def validate_plan_inputs(parts: List[Dict[str, object]], rehab_start_date: datetime.date) -> Optional[str]:
    """計画書の必須項目を確認し、問題があれば画面に出す注意文を返す（問題なければ None）。

    parts は部位ごとの {"disease_name": ..., "onset_date": ...}。部位が1つのときは「部位1」と書かない。
    """
    multi = len(parts) > 1
    for index, part in enumerate(parts):
        where = f"部位{index + 1}の" if multi else ""
        if not part.get("disease_name"):
            return f"{where}傷病名を入力してください（『① 基本情報』タブ）"
        if rehab_start_date < part["onset_date"]:
            return f"リハ開始日が{where}発症日より前です。日付を確認してください"
    return None
