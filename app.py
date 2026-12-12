import datetime
import logging
import copy
import time
from typing import Dict, List

import streamlit as st

import gemini_client
from evaluation_config import JOINT_CONFIG, NRS_OPTIONS, ROM_FACTORS, SIDE_OPTIONS, SIDED_SPECIAL_TESTS, SPECIAL_TEST_HELP, SPECIAL_TEST_RESULTS, SPECIAL_TEST_SIDES
from plan_prompt import MAX_PLAN_PARTS, PlanPart, build_rehabilitation_plan_prompt
from plan_validation import validate_plan_inputs
from gemini_errors import (
    classify_gemini_error,
    describe_for_log,
    is_model_unavailable_error,
    is_rate_limit_error,
    is_service_unavailable_error,
)
from gemini_retry import open_stream_with_retry
from input_backup import (
    MODE_NAMES,
    build_backup_file_name,
    build_backup_text,
    build_reset_value,
    is_backup_target_key,
    parse_backup_text,
)

st.set_page_config(page_title="柔道整復師カルテAIアシスタント", layout="wide")

# Gemini failures are written to the server log (Streamlit Cloud: "Manage app"
# -> logs) so the real reason can be checked; the UI only shows fixed text.
logger = logging.getLogger("judo_karte_app")

# サイドバーの「使用するAIモデル」。値が "auto" のときは下の切り替え順の先頭から使う。
# 2026-12時点のGoogle公式の料金ページで「無料枠あり」と確認できたモデルだけを並べている。
# （gemini-2.5-flash は新規の無料キーでは使えないことがあり、
#   gemini-flash-latest は指す先のモデルが予告なく変わるため外した）
AUTO_MODEL = "auto"
MODEL_OPTIONS = {
    "おまかせ（おすすめ）": AUTO_MODEL,
    "Gemini 3.8 Flash（高品質）": "gemini-3.8-flash",
    "Gemini 3.6 Flash": "gemini-3.6-flash",
    "Gemini 3.5 Flash-Lite（速い・軽い）": "gemini-3.5-flash-lite",
}

# 利用上限（429）・混雑（503が続く）・利用不可（404）のときは、この順に次のモデルへ切り替える。
# 無料枠の上限はモデルごとに別々なので、候補を増やすほど「全部だめ」になりにくい。
# どのモデルを選んでも、選んだモデルを先頭にして残りを順に試す。
GEMINI_FALLBACK_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
)
GEMINI_MODEL_NAMES = {
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-3.6-flash": "Gemini 3.6 Flash",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
    "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
    "gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite",
}
FALLBACK_REASONS = {
    "rate_limit": "上位モデルの利用上限に達した",
    "service_unavailable": "上位モデルが混雑していた",
    "model_unavailable": "選択したモデルが現在利用できなかった",
}

# 一度「上限」「利用不可」になったモデルは、しばらく同じ利用者の画面では後回しにする。
# 毎回だめなモデルから試して待たされるのを防ぐため（st.session_state は利用者ごとに別）。
COOLDOWN_SECONDS = {
    "rate_limit": 60,                # 1分あたりの上限。すぐ回復する
    "rate_limit_daily": 6 * 60 * 60,  # 1日あたりの上限。しばらく回復しない
    "model_unavailable": 12 * 60 * 60,
}

JST = datetime.timezone(datetime.timedelta(hours=9), "JST")


def today_jst() -> datetime.date:
    """日付欄の初期値。Streamlit Cloud のサーバーはUTCなので、日本時間に直す。"""
    return datetime.datetime.now(JST).date()


def set_exclusive_checkbox(selected_key: str, other_key: str) -> None:
    if st.session_state.get(selected_key, False):
        st.session_state[other_key] = False


def exclusive_checkbox_pair(item_label: str, negative_label: str, positive_label: str, key_prefix: str) -> str:
    label_col, negative_col, positive_col = st.columns([2.2, 1.2, 1.2])
    negative_key = f"{key_prefix}_negative"
    positive_key = f"{key_prefix}_positive"
    with label_col:
        st.write(item_label)
    with negative_col:
        negative_checked = st.checkbox(
            negative_label,
            key=negative_key,
            on_change=set_exclusive_checkbox,
            args=(negative_key, positive_key),
        )
    with positive_col:
        positive_checked = st.checkbox(
            positive_label,
            key=positive_key,
            on_change=set_exclusive_checkbox,
            args=(positive_key, negative_key),
        )
    if positive_checked:
        return positive_label
    if negative_checked:
        return negative_label
    return "未評価"


def render_rom_assessment(key_base: str, motions: List[str]) -> Dict[str, Dict[str, object]]:
    results: Dict[str, Dict[str, object]] = {}
    st.subheader("📐 ROM評価")
    st.caption("『制限なし』『制限あり』のどちらかを選択します。両方未選択は未評価です。")
    for index, motion in enumerate(motions):
        status = exclusive_checkbox_pair(motion, "制限なし", "制限あり", f"{key_base}_rom_{index}")
        factors: List[str] = []
        if status == "制限あり":
            factors = st.multiselect(
                f"{motion}の制限因子（複数選択可）",
                ROM_FACTORS,
                key=f"{key_base}_rom_factors_{index}",
            )
        results[motion] = {"status": status, "factors": factors}
        st.divider()
    return results


def render_binary_assessment(title: str, icon: str, key_base: str, items: List[str], negative_label: str, positive_label: str, key_name: str) -> Dict[str, str]:
    results: Dict[str, str] = {}
    st.subheader(f"{icon} {title}")
    st.caption("両方未選択の場合は未評価です。")
    for index, item in enumerate(items):
        results[item] = exclusive_checkbox_pair(
            item,
            negative_label,
            positive_label,
            f"{key_base}_{key_name}_{index}",
        )
        st.divider()
    return results


def special_test_entries(joint: str, side: str, tests: List[str]):
    """画面に並べるスペシャルテストの欄を (表示名, キーの番号, 元のテスト名) で返す。

    頸部・胸腰部の左右があるテストと、四肢で「両側」を選んだときは、右・左の2つの欄に分ける。
    キーの番号は「テストの並び順」＋「_右/_左」。左右なしは以前と同じ番号だけのキーにする（保存ファイルとの互換のため）。
    """
    sided = set(SIDED_SPECIAL_TESTS.get(joint, []))
    entries = []
    for index, test_name in enumerate(tests):
        if test_name in sided or (side == "両側" and joint not in SIDED_SPECIAL_TESTS):
            for test_side in SPECIAL_TEST_SIDES:
                entries.append((f"{test_name}（{test_side}）", f"{index}_{test_side}", test_name))
        else:
            entries.append((test_name, str(index), test_name))
    return entries


def render_special_tests(key_base: str, joint: str, side: str, tests: List[str]) -> Dict[str, Dict[str, str]]:
    results: Dict[str, Dict[str, str]] = {}
    st.subheader("🧪 スペシャルテスト")
    st.caption("各テストの結果を選び、陽性・判定困難の場合は所見を補足できます。テスト名の横の「？」で方法と陽性所見を確認できます。")
    if joint in SIDED_SPECIAL_TESTS:
        st.caption("症状の出る側がわかるよう、左右があるテストは（右）（左）に分けています。")
    elif side == "両側":
        st.caption("「両側」を選んでいるので、すべてのテストを（右）（左）に分けています。")
    entries = special_test_entries(joint, side, tests)
    has_sides = any(key_suffix.endswith(tuple(SPECIAL_TEST_SIDES)) for _, key_suffix, _ in entries)
    # テストが増えたので、横に並べて縦に長くなりすぎないようにする。所見欄は陽性・判定困難のときだけ出す。
    # 左右に分けるときは2列にして、同じテストの（右）（左）が必ず同じ行に並ぶようにする。
    columns_per_row = 2 if has_sides else 3
    rows: List[list] = []
    for entry in entries:
        is_sided = entry[1].endswith(tuple(SPECIAL_TEST_SIDES))
        if is_sided and entry[1].endswith(SPECIAL_TEST_SIDES[0]):
            rows.append([entry])  # （右）で新しい行を始める
        elif is_sided:
            rows[-1].append(entry)  # （左）は（右）と同じ行
        elif rows and len(rows[-1]) < columns_per_row and not rows[-1][0][1].endswith(tuple(SPECIAL_TEST_SIDES)):
            rows[-1].append(entry)
        else:
            rows.append([entry])
    for row in rows:
        columns = st.columns(columns_per_row)
        for offset, (label, key_suffix, test_name) in enumerate(row):
            with columns[offset]:
                result = st.selectbox(
                    label,
                    SPECIAL_TEST_RESULTS,
                    key=f"{key_base}_special_result_{key_suffix}",
                    help=SPECIAL_TEST_HELP.get(test_name),  # 「？」に方法と陽性所見を表示
                )
                note = ""
                if result in ["陽性", "判定困難"]:
                    note = st.text_input(
                        f"{label}の所見（任意）",
                        placeholder="例：疼痛誘発、不安感、クリック",
                        key=f"{key_base}_special_note_{key_suffix}",
                    )
            results[label] = {"result": result, "note": note}
    return results


def format_rom_results(results: Dict[str, Dict[str, object]]) -> str:
    lines = []
    for motion, data in results.items():
        status = str(data["status"])
        factors = data.get("factors", [])
        if status == "制限あり" and factors:
            lines.append(f"・{motion}：制限あり（制限因子：{', '.join(factors)}）")
        else:
            lines.append(f"・{motion}：{status}")
    return "\n".join(lines)


def format_binary_results(results: Dict[str, str]) -> str:
    return "\n".join(f"・{item}：{status}" for item, status in results.items())


def format_special_results(results: Dict[str, Dict[str, str]]) -> str:
    """実施したテストだけを並べ、残りは「上記以外は未実施」とまとめる。

    テストが部位あたり最大17項目に増えたため、未実施を1行ずつ送るとAIへの入力が長くなり、
    実施した結果が埋もれやすくなる。
    """
    lines = []
    for test_name, data in results.items():
        if data["result"] == "未実施":
            continue
        suffix = f"（{data['note']}）" if data["note"] else ""
        lines.append(f"・{test_name}：{data['result']}{suffix}")
    if not lines:
        return "・すべて未実施"
    if len(lines) < len(results):
        lines.append("・上記以外のテストは未実施")
    return "\n".join(lines)


def _model_cooldowns() -> Dict[str, float]:
    """モデルごとの「この時刻までは後回し」を session_state に保持する。"""
    store = st.session_state.get("model_cooldowns")
    if not isinstance(store, dict):
        store = {}
        st.session_state["model_cooldowns"] = store
    return store


def fallback_candidates(selected_model: str) -> List[str]:
    """選んだモデルを先頭に、残りの無料モデルを順に並べる（後回し中のモデルは最後へ）。"""
    first = GEMINI_FALLBACK_MODELS[0] if selected_model == AUTO_MODEL else selected_model
    candidates = list(dict.fromkeys([first, *GEMINI_FALLBACK_MODELS]))
    now = time.time()
    cooldowns = _model_cooldowns()
    ready = [m for m in candidates if cooldowns.get(m, 0) <= now]
    waiting = [m for m in candidates if cooldowns.get(m, 0) > now]
    return ready + waiting


def _remember_failure(model_id: str, exc: Exception) -> None:
    if is_model_unavailable_error(exc):
        seconds = COOLDOWN_SECONDS["model_unavailable"]
    elif is_rate_limit_error(exc):
        text = str(exc).lower().replace(" ", "")
        # 「limit: 0」はそのキーの無料枠ではそもそも使えないモデル。回数に関係なく毎回失敗するので長く後回しにする。
        no_free_quota = "limit:0" in text
        daily = "perday" in text
        if no_free_quota:
            seconds = COOLDOWN_SECONDS["model_unavailable"]
        else:
            seconds = COOLDOWN_SECONDS["rate_limit_daily" if daily else "rate_limit"]
    else:
        return
    _model_cooldowns()[model_id] = time.time() + seconds


def open_first_available_stream(client, selected_model: str, prompt: str):
    """Return (model_id, first_text, rest, fallback_reason) or raise the last error."""
    candidates = fallback_candidates(selected_model)
    fallback_reason = None
    for index, model_id in enumerate(candidates):
        try:
            first_text, rest = open_stream_with_retry(client, model_id, prompt)
            return model_id, first_text, rest, fallback_reason
        except Exception as exc:
            logger.warning("Gemini request failed: model=%s %s", model_id, describe_for_log(exc))
            _remember_failure(model_id, exc)
            has_next = index + 1 < len(candidates)
            if has_next and is_model_unavailable_error(exc):
                fallback_reason = fallback_reason or "model_unavailable"
                continue
            if has_next and is_rate_limit_error(exc):
                fallback_reason = fallback_reason or "rate_limit"
                continue
            if has_next and is_service_unavailable_error(exc):
                fallback_reason = fallback_reason or "service_unavailable"
                continue
            raise
    raise RuntimeError("no Gemini model candidates")  # unreachable: candidates is never empty


def generate_with_gemini(gemini_key: str, selected_model: str, prompt: str, spinner_text: str, result_key: str = "") -> None:
    try:
        with st.spinner(spinner_text):
            client = gemini_client.make_client(gemini_key)
            model_id, result_text, rest, fallback_reason = open_first_available_stream(client, selected_model, prompt)
    except Exception as exc:
        st.error(classify_gemini_error(exc))
        return

    model_name = GEMINI_MODEL_NAMES.get(model_id, model_id)
    if fallback_reason:
        st.info(f"{FALLBACK_REASONS[fallback_reason]}ため、{model_name}で生成しました。")
    st.subheader("✨ 出力結果")
    output = st.empty()
    output.text(result_text)
    try:
        # Show text as it arrives so the user is not left staring at a spinner.
        for chunk in rest:
            result_text += chunk
            output.text(result_text)
    except Exception as exc:
        logger.warning("Gemini stream interrupted: model=%s %s", model_id, describe_for_log(exc))
        st.error(classify_gemini_error(exc))
        if not result_text:
            output.empty()
            return
        st.warning("途中までの出力です。必要に応じて再生成してください。")
    if not result_text:
        output.empty()
        st.error("AIから文章が返ってきませんでした。入力内容を確認して、もう一度お試しください。")
        return
    output.text_area("Copy & Paste", result_text, height=700)
    st.caption(f"使用したAIモデル：{model_name}")
    if result_key:
        # 生成結果を保存しておく。ほかの入力欄を触って画面が再実行されても結果が消えないようにするため。
        st.session_state[result_key] = {"text": result_text, "model": model_name}


def show_saved_result(result_key: str) -> None:
    """前回の生成結果を表示する（生成ボタンを押していない再実行のとき）。"""
    saved = st.session_state.get(result_key)
    if not isinstance(saved, dict):
        return
    st.subheader("✨ 出力結果（前回生成分）")
    st.caption("入力を変えた場合は、もう一度生成してください。")
    st.text_area("Copy & Paste", saved["text"], height=700)
    st.caption(f"使用したAIモデル：{saved['model']}")
    if st.button("🗑️ この結果を消す", key=f"{result_key}_clear"):
        del st.session_state[result_key]
        st.rerun()


MODE_LABELS = {"new": "① 新患カルテ作成", "plan": "② リハビリテーション計画書作成"}
MODE_STATE_KEY = "app_mode"
BACKUP_UPLOADER_KEY = "backup_uploader"
BACKUP_MESSAGE_STATE_KEY = "backup_load_message"
# 入力欄の初期値（最初に表示されたときの値）。読み込み前に入力を初期値へ戻すために覚えておく
WIDGET_DEFAULTS_STATE_KEY = "_widget_defaults"
BACKUP_LOADED_KEYS_STATE_KEY = "_backup_loaded_keys"


def remember_input_defaults() -> None:
    """画面の最後に呼び、初めて表示された入力欄の値を初期値として覚える（読み込んだ値は除く）。"""
    defaults = st.session_state.setdefault(WIDGET_DEFAULTS_STATE_KEY, {})
    loaded_keys = st.session_state.get(BACKUP_LOADED_KEYS_STATE_KEY, set())
    for key in list(st.session_state.keys()):
        key = str(key)
        if key in defaults or key in loaded_keys:
            continue
        if any(is_backup_target_key(key, mode) for mode in MODE_LABELS):
            defaults[key] = copy.deepcopy(st.session_state[key])


def restore_input_defaults(mode: str) -> None:
    """そのモードの入力欄を初期値に戻す。

    del や clear() では画面側に古い入力が残るため、各キーへ初期値を「代入」して画面にも反映させる。
    """
    defaults = st.session_state.get(WIDGET_DEFAULTS_STATE_KEY, {})
    today = today_jst()
    for key in list(st.session_state.keys()):
        key = str(key)
        if not is_backup_target_key(key, mode):
            continue
        current_value = st.session_state[key]
        if isinstance(current_value, datetime.date):
            st.session_state[key] = today
        elif key in defaults:
            st.session_state[key] = copy.deepcopy(defaults[key])
        else:
            st.session_state[key] = build_reset_value(current_value, today)
    st.session_state.pop(f"{mode}_result", None)


def load_input_backup() -> None:
    """サイドバーの「読み込む」ボタンで実行。

    コールバックは画面を作る前に動くので、ここなら入力欄の値を安全に書き換えられる。
    """
    uploaded_file = st.session_state.get(BACKUP_UPLOADER_KEY)
    if uploaded_file is None:
        st.session_state[BACKUP_MESSAGE_STATE_KEY] = ("warning", "先に読み込むファイルを選んでください。")
        return
    try:
        mode, values = parse_backup_text(uploaded_file.getvalue().decode("utf-8-sig"))
    except UnicodeDecodeError:
        st.session_state[BACKUP_MESSAGE_STATE_KEY] = ("error", "文字コードを読み取れませんでした。このアプリで保存したファイルか確認してください。")
        return
    except ValueError as error:
        st.session_state[BACKUP_MESSAGE_STATE_KEY] = ("error", str(error))
        return
    # 今の入力を初期値に戻してから、ファイルの内容に置き換える（前の患者の入力を残さないため）
    restore_input_defaults(mode)
    for key, value in values.items():
        st.session_state[key] = value
    st.session_state[BACKUP_LOADED_KEYS_STATE_KEY] = set(values.keys())
    st.session_state[MODE_STATE_KEY] = MODE_LABELS[mode]  # 保存したときの画面に切り替える
    st.session_state[BACKUP_MESSAGE_STATE_KEY] = (
        "success",
        f"{MODE_NAMES[mode]}の入力内容を読み込みました（{len(values)}項目）。内容を確認してから生成してください。",
    )


def render_input_backup_download(mode: str) -> None:
    """生成ボタンの近くに置く「入力内容をファイルに保存」ボタン。エラーで生成できなかったときの控え用。"""
    exported_at = datetime.datetime.now(JST)
    st.download_button(
        "📄 入力内容をファイルに保存（エラー時の控え）",
        data=build_backup_text(st.session_state, mode, exported_at).encode("utf-8-sig"),
        file_name=build_backup_file_name(mode, exported_at),
        mime="text/plain",
        on_click="ignore",  # 押しても画面を再実行しない（生成結果が消えないように）
        key=f"{mode}_backup_download",
        width="stretch",
        help="今の入力内容をテキストファイルで保存します。サイドバーの「保存した入力内容を読み込む」で元に戻せます。",
    )
    st.caption(
        "保存したファイルには患者さんの評価内容が含まれます（APIキーは含みません）。"
        "院内のPCにだけ保存し、使い終わったら削除してください。"
    )


def render_backup_loader() -> None:
    """サイドバーの読み込み欄。ファイルを選んでからボタンを押す2段階にして、誤って上書きしないようにする。"""
    with st.expander("📂 保存した入力内容を読み込む", expanded=bool(st.session_state.get(BACKUP_MESSAGE_STATE_KEY))):
        st.file_uploader("「入力内容をファイルに保存」で保存したファイル（.txt）", type=["txt"], key=BACKUP_UPLOADER_KEY)
        st.button(
            "📥 この内容を読み込む（今の入力は上書きされます）",
            key="btn_load_backup",
            on_click=load_input_backup,
            width="stretch",
        )
        message = st.session_state.pop(BACKUP_MESSAGE_STATE_KEY, None)
        if message:
            getattr(st, message[0])(message[1])


def render_new_patient_mode(gemini_key: str, selected_model: str) -> None:
    with st.sidebar:
        st.divider()
        st.header("📋 分類設定")
        category = st.selectbox("【疾患分類】を選択", ["骨折", "捻挫", "脱臼", "慢性疾患"], key="new_category")
        region = st.selectbox("【部位】を選択", ["上肢", "下肢", "体幹"], key="new_region")

    st.header(f"📝 新患カルテ入力（{category} - {region}）")
    c_info1, c_info2 = st.columns(2)
    with c_info1:
        diagnosis = st.text_input("病名（傷病名）", placeholder="例：右橈骨遠位端骨折", key="new_diagnosis")
    with c_info2:
        onset_date = st.date_input("発症日（受傷日）", today_jst(), key="new_onset_date")

    st.divider()
    st.subheader("📋 Risk factor & scheduleに関する指示")
    st.write("◯固定部位・方法")
    selected_fix_r: List[str] = []
    selected_fix_l: List[str] = []
    selected_fix_trunk: List[str] = []
    fix_extra = ""

    if region in ["上肢", "下肢"]:
        if region == "上肢":
            fix_options = ["BE", "AE", "プライトン", "アルフェンス", "テーピング", "サポーター"]
            extra_placeholder = "例：デゾー固定、バディテーピングなど"
        else:
            fix_options = ["BE", "AE", "プライトン", "アルフェンス", "テーピング", "サポーター", "松葉杖"]
            extra_placeholder = "例：U字シーネ、厚紙副子など"
        c_fix_r, c_fix_l = st.columns(2)
        with c_fix_r:
            st.write("『右』")
            for option in fix_options:
                if st.checkbox(f"右：{option}", key=f"new_fix_r_{option}"):
                    selected_fix_r.append(option)
        with c_fix_l:
            st.write("『左』")
            for option in fix_options:
                if st.checkbox(f"左：{option}", key=f"new_fix_l_{option}"):
                    selected_fix_l.append(option)
        fix_extra = st.text_input("その他（例外・詳細）", placeholder=extra_placeholder, key="new_fix_extra")
    else:
        c_fix_t1, c_fix_t2 = st.columns(2)
        with c_fix_t1:
            for option in ["クラビクルバンド", "コルセット", "サポーター"]:
                if st.checkbox(option, key=f"new_fix_t_{option}"):
                    selected_fix_trunk.append(option)
        with c_fix_t2:
            fix_extra = st.text_input("その他（例外・詳細）", placeholder="例：鎖骨固定帯の種類など", key="new_fix_extra_trunk")

    fix_summary = ""
    if region in ["上肢", "下肢"]:
        if selected_fix_r:
            fix_summary += f"右：{', '.join(selected_fix_r)} "
        if selected_fix_l:
            fix_summary += f"左：{', '.join(selected_fix_l)} "
        if fix_extra:
            fix_summary += f"({fix_extra})"
    else:
        if selected_fix_trunk:
            fix_summary += f"{', '.join(selected_fix_trunk)} "
        if fix_extra:
            fix_summary += f"({fix_extra})"
    if not fix_summary:
        fix_summary = "特記なし"

    schedule = st.text_input("◯固定、または荷重スケジュール", value="2週間の継続固定を予定", key="new_schedule")
    st.divider()
    st.subheader("🏠 社会的背景(FIM別紙計画書内)")
    social_bg = st.text_input("職業、趣味、家事活動など", placeholder="例：事務職（PC作業メイン）", key="new_social_bg")
    st.divider()
    st.subheader("🩺 当日の治療状況")
    symptoms = st.text_area("○症状", placeholder="例：右手関節の腫脹、熱感、運動時痛あり。", key="new_symptoms")
    # 初期値の文例。松葉歩行訓練は下肢のときだけ入れる（上肢・体幹で消し忘れると事実と違う記録になるため）。
    default_treatment = "残存機能促通による代償ADL習得訓練\nADL指導\n患部外筋力促通運動"
    if region == "下肢":
        default_treatment += "\n松葉歩行訓練"
    treatment = st.text_area("○実施内容", value=default_treatment, height=120, key=f"new_treatment_{region}")
    future_plan = st.text_area("○今後の治療計画", placeholder="例：固定期間経過後、炎症の沈静化を確認しROM exへ移行する。", height=100, key="new_future_plan")
    reasoning = st.text_area("○臨床推論", placeholder="例：受傷機転は転倒時の手掌接地。", height=120, key="new_reasoning")
    st.divider()
    st.subheader("⚡ 消炎鎮痛及び物理療法")
    c_pt1, c_pt2 = st.columns(2)
    with c_pt1:
        pt_region = st.text_input("部位", placeholder="例：右手関節周囲", key="new_pt_region")
    with c_pt2:
        pt_menu = st.text_input("メニュー", placeholder="例：アイシング", key="new_pt_menu")
    st.divider()
    next_visit = st.text_input("📅 次回", placeholder="例：明日、固定の適合状態確認および症状経過観察のため来院予定。", key="new_next_visit")
    st.divider()

    # エラーで生成できなかったときに備えて、入力内容をファイルに控えられるようにする
    render_input_backup_download("new")
    if st.button("🚀 カルテ生成開始", width="stretch", key="new_generate"):
        if not gemini_key:
            st.error("APIキーを入力してください")
        elif not diagnosis:
            st.warning("病名を入力してください")
        else:
            prompt = f"""
あなたは接骨院に勤務する優秀な柔道整復師です。
以下の入力データを元に、指定された出力フォーマットに沿って新患カルテを作成してください。

【重要】
・強調記号やカッコ【】は、見出しを含め一切使用しないでください。
・各見出しの直後や文章の区切りで積極的に改行してください。
・固定方法、スケジュール、物理療法は入力内容をそのまま簡潔に出力してください。

【患者データ】
・疾患分類：{category}
・部位：{region}
・傷病名：{diagnosis}
・発症日（受傷日）：{onset_date.strftime('%Y年%m月%d日')}
・固定部位・方法：{fix_summary}
・固定、または荷重スケジュール：{schedule}
・職業、趣味、家事活動など：{social_bg}
・症状：{symptoms}
・実施内容：{treatment}
・今後の治療計画：{future_plan}
・臨床推論：{reasoning}
・物理療法部位：{pt_region}
・物理療法メニュー：{pt_menu}
・次回：{next_visit}

【出力フォーマット】
発症日（受傷日）：

◆Risk factor & scheduleに関する指示
◯固定部位・方法

◯固定、または荷重スケジュール

◆社会的背景(FIM別紙計画書内)
職業、趣味、家事活動など

◆当日の治療状況
○症状:

○実施内容:

○今後の治療計画:

○臨床推論:

◆消炎鎮痛及び物理療法
部位：
メニュー：

次回：
"""
            generate_with_gemini(gemini_key, selected_model, prompt, "AIがカルテを生成中...", "new_result")
    else:
        show_saved_result("new_result")


def count_evaluated(results: Dict[str, object]) -> str:
    """「入力済み 3/6」のような入力状況の表示用。"""
    done = 0
    for value in results.values():
        status = value.get("status", value.get("result")) if isinstance(value, dict) else value
        if status not in ("未評価", "未実施"):
            done += 1
    return f"{done}/{len(results)}"


CIRCLED_NUMBERS = "①②③④⑤⑥⑦⑧⑨"
PART_COUNT_KEY = "plan_part_count"


def part_key(part_index: int, name: str) -> str:
    """部位ごとの入力欄のキー。

    部位1は以前（1部位だけだった頃）と同じキーにして、前に保存したファイルを部位1として読み込めるようにする。
    部位2・3は plan_p2_〜 / plan_p3_〜 にして、右膝と左膝のように同じ関節を選んでも入力がまざらないようにする。
    """
    return f"plan_{name}" if part_index == 0 else f"plan_p{part_index + 1}_{name}"


def render_part_basic_info(part_index: int, part_count: int) -> Dict[str, object]:
    """①基本情報タブの1部位分（関節・左右・傷病名・発症日）。"""
    with st.container(border=True):
        if part_count > 1:
            st.markdown(f"#### 部位{part_index + 1}")
        col1, col2, col3, col4 = st.columns([1.3, 0.8, 1.9, 1.2])
        with col1:
            joint = st.selectbox("対象関節・部位", list(JOINT_CONFIG.keys()), key=part_key(part_index, "joint"))
        with col2:
            side = st.selectbox("左右", SIDE_OPTIONS, key=part_key(part_index, "side"))
        with col3:
            disease_name = st.text_input(
                "傷病名（必須）",
                placeholder="例：右膝内側側副靱帯損傷",
                key=part_key(part_index, "disease_name"),
            )
        with col4:
            onset_date = st.date_input("発症日（受傷日）", today_jst(), key=part_key(part_index, "onset_date"))
    return {"joint": joint, "side": side, "disease_name": disease_name, "onset_date": onset_date}


def render_part_assessment(part_index: int, basic: Dict[str, object]) -> Dict[str, object]:
    """部位タブの中身。疼痛〜スペシャルテストを小タブに分ける（縦に長くなりすぎないように）。"""
    joint = str(basic["joint"])
    config = JOINT_CONFIG[joint]
    key_base = part_key(part_index, joint)
    sub_tabs = st.tabs(["🔥 疼痛", "📐 ROM", "💪 MMT", "🖐️ 感覚", "🧪 スペシャルテスト"])
    with sub_tabs[0]:
        st.subheader("🔥 疼痛評価")
        pain_col1, pain_col2, pain_col3 = st.columns(3)
        with pain_col1:
            rest_nrs = st.selectbox("安静時NRS", NRS_OPTIONS, key=part_key(part_index, "rest_nrs"))
        with pain_col2:
            movement_nrs = st.selectbox("動作時NRS", NRS_OPTIONS, key=part_key(part_index, "movement_nrs"))
        with pain_col3:
            night_nrs = st.selectbox("夜間痛NRS", NRS_OPTIONS, key=part_key(part_index, "night_nrs"))
        pain_location = st.text_input("疼痛部位", placeholder="例：右膝関節内側、膝蓋骨周囲", key=part_key(part_index, "pain_location"))
        pain_trigger = st.text_input("疼痛を誘発する動作", placeholder="例：階段降段、立ち上がり、歩行開始時", key=part_key(part_index, "pain_trigger"))
        pain_quality = st.text_input("疼痛の性質", placeholder="例：鋭い痛み、鈍痛、灼熱感", key=part_key(part_index, "pain_quality"))
    with sub_tabs[1]:
        rom_results = render_rom_assessment(key_base, config["rom"])
    with sub_tabs[2]:
        mmt_results = render_binary_assessment("MMT評価", "💪", key_base, config["mmt"], "筋力低下なし", "筋力低下あり", "mmt")
    with sub_tabs[3]:
        sensory_results = render_binary_assessment("感覚検査", "🖐️", key_base, config["sensory"], "感覚異常なし", "感覚異常あり", "sensory")
    with sub_tabs[4]:
        special_results = render_special_tests(key_base, joint, str(basic["side"]), config["special_tests"])
    return {
        "rest_nrs": rest_nrs,
        "movement_nrs": movement_nrs,
        "night_nrs": night_nrs,
        "pain_location": pain_location,
        "pain_trigger": pain_trigger,
        "pain_quality": pain_quality,
        "rom": rom_results,
        "mmt": mmt_results,
        "sensory": sensory_results,
        "special": special_results,
    }


def part_tab_label(number: int, part_index: int, basic: Dict[str, object]) -> str:
    return f"{CIRCLED_NUMBERS[number - 1]} 部位{part_index + 1}：{basic['joint']}（{basic['side']}）"


def render_plan_mode(gemini_key: str, selected_model: str) -> None:
    st.header("📑 リハビリテーション計画書入力")
    st.info("上のタブを左から順に入力し、最後の『生成』タブで計画書用の文章を作ります。部位は最大3つまでまとめて1つの計画書にできます。")

    # 部位の数は先に決める（タブの数が変わるため）。値は①基本情報タブの選択欄と同じキーで共有する。
    part_count = int(st.session_state.get(PART_COUNT_KEY, 1) or 1)
    part_count = min(max(part_count, 1), MAX_PLAN_PARTS)
    # 部位の基本情報（関節・左右）はタブ名に使うので、前回の入力値から先に読んでおく
    preview = [
        {
            "joint": st.session_state.get(part_key(i, "joint"), list(JOINT_CONFIG.keys())[0]),
            "side": st.session_state.get(part_key(i, "side"), SIDE_OPTIONS[0]),
        }
        for i in range(part_count)
    ]
    # タブ：①基本情報 → 部位ごとのタブ → 生活・所見 → 生成
    labels = ["① 基本情報"]
    labels += [part_tab_label(i + 2, i, preview[i]) for i in range(part_count)]
    labels += [f"{CIRCLED_NUMBERS[part_count + 1]} 生活・所見", f"{CIRCLED_NUMBERS[part_count + 2]} 生成"]
    tabs = st.tabs(labels)

    with tabs[0]:
        st.subheader("🧾 基本情報")
        st.caption("患者さんの氏名・IDなど個人を特定できる情報は入力しないでください（AIに送信されます）。")
        st.radio(
            "部位の数",
            list(range(1, MAX_PLAN_PARTS + 1)),
            format_func=lambda n: f"{n}部位",
            horizontal=True,
            key=PART_COUNT_KEY,
        )
        st.caption("部位の数や関節を変えると、上のタブ名が切り替わります。")
        basics = [render_part_basic_info(i, part_count) for i in range(part_count)]
        rehab_start_date = st.date_input("リハ開始日（全部位共通）", today_jst(), key="plan_rehab_start_date")

    assessments = []
    for i in range(part_count):
        with tabs[i + 1]:
            st.subheader(f"部位{i + 1}：{basics[i]['side']}{basics[i]['joint']}　{basics[i]['disease_name'] or '（傷病名未入力）'}")
            assessments.append(render_part_assessment(i, basics[i]))

    with tabs[part_count + 1]:
        st.subheader("📝 計画書作成のための補足情報（全部位共通）")
        participation = st.text_area("生活上の困りごと・参加制限（任意）", placeholder="例：通勤時の歩行、仕事中の立位、家事動作に支障がある", height=120, key="plan_participation")
        clinical_note = st.text_area("柔道整復師所見・補足（任意）", placeholder="例：腫脹、圧痛、歩容、固定状況、治癒経過など。部位ごとの所見は「膝：〜」のように書くとAIが区別しやすくなります", height=120, key="plan_clinical_note")

    with tabs[part_count + 2]:
        st.subheader("✅ 入力状況の確認")
        rows = []
        for i, (basic, data) in enumerate(zip(basics, assessments)):
            pain_entered = any(v != "未評価" for v in (data["rest_nrs"], data["movement_nrs"], data["night_nrs"])) or any(
                (data["pain_location"], data["pain_trigger"], data["pain_quality"])
            )
            rows.append(
                f"| 部位{i + 1}：{basic['side']}{basic['joint']} "
                f"| {basic['disease_name'] or '⚠️ 未入力（必須）'} "
                f"| {'入力あり' if pain_entered else '未入力'} "
                f"| {count_evaluated(data['rom'])} | {count_evaluated(data['mmt'])} "
                f"| {count_evaluated(data['sensory'])} | {count_evaluated(data['special'])} |"
            )
        st.markdown(
            "| 部位 | 傷病名 | 疼痛 | ROM | MMT | 感覚 | テスト実施 |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows)
        )
        st.caption(f"生活・所見：{'入力あり' if (participation or clinical_note) else '未入力'}　／　未入力の項目は、AIが『評価情報なし』として扱います。")

        render_input_backup_download("plan")
        if st.button("🚀 計画書生成開始", width="stretch", key="plan_generate"):
            validation_warning = validate_plan_inputs(basics, rehab_start_date)
            if not gemini_key:
                st.error("APIキーを入力してください（左のサイドバー）")
            elif validation_warning:
                st.warning(validation_warning)
            else:
                parts = [
                    PlanPart(
                        joint=str(basic["joint"]),
                        side=str(basic["side"]),
                        disease_name=str(basic["disease_name"]),
                        onset_date=basic["onset_date"],
                        rest_nrs=data["rest_nrs"],
                        movement_nrs=data["movement_nrs"],
                        night_nrs=data["night_nrs"],
                        pain_location=data["pain_location"],
                        pain_trigger=data["pain_trigger"],
                        pain_quality=data["pain_quality"],
                        rom_summary=format_rom_results(data["rom"]),
                        mmt_summary=format_binary_results(data["mmt"]),
                        sensory_summary=format_binary_results(data["sensory"]),
                        special_summary=format_special_results(data["special"]),
                    )
                    for basic, data in zip(basics, assessments)
                ]
                prompt = build_rehabilitation_plan_prompt(
                    parts=parts,
                    rehab_start_date=rehab_start_date,
                    participation=participation,
                    clinical_note=clinical_note,
                )
                generate_with_gemini(gemini_key, selected_model, prompt, "AIが計画書を生成中...", "plan_result")
        else:
            show_saved_result("plan_result")


def main() -> None:
    st.title("🦴 柔道整復師カルテAIアシスタント")
    with st.sidebar:
        st.header("🧭 作成モード")
        mode = st.radio("使用する機能を選択", list(MODE_LABELS.values()), key=MODE_STATE_KEY)
        render_backup_loader()
        st.divider()
        st.header("🔑 AI設定")
        gemini_key = st.text_input("Gemini APIキーを入力", type="password")
        st.caption("⚠️ 無料枠のAPIキーでは、入力内容がGoogleのサービス改善に使われる場合があります。患者を特定できる情報は入力しないか、課金を有効にしたAPIキーを使用してください。")
        st.header("🧠 モデル設定")
        selected_label = st.selectbox("使用するAIモデル", list(MODEL_OPTIONS.keys()), index=0)
        st.caption("ふだんは『おまかせ』のままでOKです。上限や混雑のときは、別の無料モデルへ自動で切り替えます。")
        selected_model = MODEL_OPTIONS[selected_label]

    if mode == MODE_LABELS["new"]:
        render_new_patient_mode(gemini_key, selected_model)
    else:
        render_plan_mode(gemini_key, selected_model)
    remember_input_defaults()


if __name__ == "__main__":
    main()
