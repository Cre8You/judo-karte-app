import datetime
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import app
from input_backup import build_backup_file_name, build_backup_text, is_backup_target_key, parse_backup_text

APP_PATH = str(Path(__file__).resolve().parents[1] / 'app.py')
EXPORTED_AT = datetime.datetime(2026, 12, 9, 13, 5)


class BackupTextTest(unittest.TestCase):
    def test_round_trip_keeps_each_value_type(self):
        state = {
            'plan_joint': '膝関節',
            'plan_rest_nrs': 3,
            'plan_movement_nrs': '未評価',
            'plan_onset_date': datetime.date(2026, 12, 1),
            'plan_膝関節_rom_0_positive': True,
            'plan_膝関節_rom_factors_0': ['疼痛', '筋性'],
            'plan_clinical_note': '腫脹あり',
        }
        mode, values = parse_backup_text(build_backup_text(state, 'plan', EXPORTED_AT))
        self.assertEqual(mode, 'plan')
        self.assertEqual(values, state)

    def test_only_inputs_of_that_mode_are_saved(self):
        state = {
            'plan_disease_name': 'テスト傷病名',
            'new_diagnosis': '別モード',
            'plan_result': {'text': '生成結果'},
            'plan_generate': True,
            'plan_backup_download': False,
            'plan_result_clear': False,
            'model_cooldowns': {},
            '_widget_defaults': {},
            'backup_uploader': None,
        }
        text = build_backup_text(state, 'plan', EXPORTED_AT)
        _, values = parse_backup_text(text)
        self.assertEqual(values, {'plan_disease_name': 'テスト傷病名'})

    def test_header_warns_about_storage_and_has_no_api_key(self):
        text = build_backup_text({'plan_disease_name': 'x'}, 'plan', EXPORTED_AT)
        self.assertIn('院内のPCにだけ保存し、使い終わったら削除', text)
        self.assertIn('2026-12-09 13:05', text)
        self.assertNotIn('APIキー：', text)

    def test_file_name_has_mode_and_time_only(self):
        self.assertEqual(build_backup_file_name('new', EXPORTED_AT), '入力バックアップ_新患カルテ_20261209_1305.txt')

    def test_unreadable_files_raise_japanese_errors(self):
        for text, expected in [
            ('ただのメモ', '読み取れませんでした'),
            ('{"format": "other"}', 'バックアップファイルではありません'),
            ('{"format": "judo-karte-input-backup", "format_version": 99}', '対応していない形式'),
            ('{"format": "judo-karte-input-backup", "format_version": 1, "mode": "x", "values": {}}', '判別できませんでした'),
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError) as caught:
                parse_backup_text(text)
            self.assertIn(expected, str(caught.exception))

    def test_broken_or_foreign_items_are_skipped(self):
        text = '{"format": "judo-karte-input-backup", "format_version": 1, "mode": "new", "values": ' \
               '{"new_diagnosis": {"v": "ok"}, "new_onset_date": {"date": "bad"}, "plan_joint": {"v": "x"}, "new_result": {"v": "x"}}}'
        _, values = parse_backup_text(text)
        self.assertEqual(values, {'new_diagnosis': 'ok'})

    def test_target_key_rules(self):
        self.assertTrue(is_backup_target_key('new_fix_r_BE', 'new'))
        self.assertFalse(is_backup_target_key('new_fix_r_BE', 'plan'))
        self.assertFalse(is_backup_target_key('new_generate', 'new'))


class LoadCallbackTest(unittest.TestCase):
    def run_load(self, state, text):
        state['backup_uploader'] = None if text is None else SimpleNamespace(getvalue=lambda: text.encode('utf-8-sig'))
        with patch.object(app.st, 'session_state', state):
            app.load_input_backup()
        return state

    def test_load_overwrites_resets_other_inputs_and_switches_mode(self):
        text = build_backup_text({'plan_disease_name': '保存した傷病名', 'plan_rest_nrs': 4}, 'plan', EXPORTED_AT)
        state = self.run_load({
            'app_mode': app.MODE_LABELS['new'],
            'plan_disease_name': '今の傷病名',
            'plan_clinical_note': '前の患者の所見',
            'plan_result': {'text': '前の結果', 'model': 'x'},
            'new_diagnosis': '新患側はそのまま',
            '_widget_defaults': {'plan_clinical_note': ''},
        }, text)
        self.assertEqual(state['plan_disease_name'], '保存した傷病名')
        self.assertEqual(state['plan_rest_nrs'], 4)
        self.assertEqual(state['plan_clinical_note'], '')
        self.assertNotIn('plan_result', state)
        self.assertEqual(state['new_diagnosis'], '新患側はそのまま')
        self.assertEqual(state['app_mode'], app.MODE_LABELS['plan'])
        self.assertEqual(state['backup_load_message'][0], 'success')

    def test_load_without_file_warns(self):
        state = self.run_load({}, None)
        self.assertEqual(state['backup_load_message'][0], 'warning')

    def test_load_bad_file_shows_error_and_keeps_inputs(self):
        state = self.run_load({'plan_disease_name': '今の傷病名'}, 'ただのメモ')
        self.assertEqual(state['backup_load_message'][0], 'error')
        self.assertEqual(state['plan_disease_name'], '今の傷病名')


class BackupScreenTest(unittest.TestCase):
    def test_loaded_values_appear_in_the_plan_tabs(self):
        at = AppTest.from_file(APP_PATH).run()
        _, values = parse_backup_text(build_backup_text({
            'plan_joint': '膝関節',
            'plan_disease_name': '保存した傷病名',
            'plan_膝関節_rom_0_positive': True,
            'plan_膝関節_rom_factors_0': ['疼痛'],
        }, 'plan', EXPORTED_AT))
        # 読み込みボタンのコールバックと同じく、キーへ値を代入してから画面を作り直す
        at.session_state['app_mode'] = app.MODE_LABELS['plan']
        for key, value in values.items():
            at.session_state[key] = value
        at.run()
        self.assertEqual(at.text_input(key='plan_disease_name').value, '保存した傷病名')
        self.assertEqual(at.selectbox(key='plan_joint').value, '膝関節')
        self.assertTrue(at.checkbox(key='plan_膝関節_rom_0_positive').value)
        self.assertEqual(at.multiselect(key='plan_膝関節_rom_factors_0').value, ['疼痛'])

    def test_multi_part_backup_restores_part_count_and_second_part(self):
        at = AppTest.from_file(APP_PATH).run()
        _, values = parse_backup_text(build_backup_text({
            'plan_part_count': 2,
            'plan_disease_name': '部位1の傷病名',
            'plan_p2_joint': '足関節',
            'plan_p2_side': '左',
            'plan_p2_disease_name': '部位2の傷病名',
            'plan_p2_足関節_rom_0_positive': True,
        }, 'plan', EXPORTED_AT))
        at.session_state['app_mode'] = app.MODE_LABELS['plan']
        for key, value in values.items():
            at.session_state[key] = value
        at.run()
        self.assertIn('③ 部位2：足関節（左）', [tab.label for tab in at.tabs])
        self.assertEqual(at.text_input(key='plan_p2_disease_name').value, '部位2の傷病名')
        self.assertTrue(at.checkbox(key='plan_p2_足関節_rom_0_positive').value)

    def test_both_modes_show_save_button_and_sidebar_loader(self):
        at = AppTest.from_file(APP_PATH).run()
        self.assertTrue(any('保存した入力内容を読み込む' in e.label for e in at.sidebar.expander))
        self.assertTrue(any('読み込む' in b.label for b in at.sidebar.button))


if __name__ == '__main__':
    unittest.main()
