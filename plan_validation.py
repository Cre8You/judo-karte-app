import datetime
from typing import Optional


def validate_plan_inputs(
    disease_name: str,
    onset_date: datetime.date,
    rehab_start_date: datetime.date,
) -> Optional[str]:
    """計画書の必須項目を確認し、問題があれば画面に出す注意文を返す（問題なければ None）。"""
    if not disease_name:
        return "傷病名を入力してください（『① 基本情報』タブ）"
    if rehab_start_date < onset_date:
        return "リハ開始日が発症日より前です。日付を確認してください"
    return None
