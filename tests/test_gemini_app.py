import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from test_gemini_errors import DummyError

APP_PATH = str(Path(__file__).resolve().parents[1] / 'app.py')


def run_generation(mode):
    at = AppTest.from_file(APP_PATH).run()
    at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[mode]).run()
    at.sidebar.text_input[0].set_value('DUMMY_API_KEY')
    at.text_input(key='new_diagnosis' if mode == 0 else 'plan_disease_name').set_value('テスト傷病名')
    at.button(key='new_generate' if mode == 0 else 'plan_generate').click().run()
    return at


class GeminiAppTest(unittest.TestCase):
    def test_both_modes_display_fallback_result_and_model_name(self):
        for mode in [0, 1]:
            with self.subTest(mode=mode), patch('gemini_client.make_client'), \
                    patch('gemini_client.open_stream') as opener:
                opener.side_effect = [DummyError(code=429), ('フォールバック', iter(['生成結果']))]
                at = run_generation(mode)
                self.assertEqual(len(at.exception), 0)
                self.assertEqual(len(at.error), 0)
                self.assertEqual([item.value for item in at.text_area if item.label == 'Copy & Paste'], ['フォールバック生成結果'])
                self.assertTrue(any('Gemini 3.6 Flashで生成しました' in item.value for item in at.info))
                self.assertEqual([c.args[1] for c in opener.call_args_list], ['gemini-3.8-flash', 'gemini-3.6-flash'])
                self.assertEqual(opener.call_args_list[0].args[2], opener.call_args_list[1].args[2])

    def test_both_modes_retry_503_on_the_same_model(self):
        for mode in [0, 1]:
            with self.subTest(mode=mode), patch('gemini_client.make_client'), \
                    patch('gemini_client.open_stream') as opener, patch('gemini_retry.sleep') as sleep:
                opener.side_effect = [DummyError(code=503), ('再試行成功', iter([]))]
                at = run_generation(mode)
                self.assertEqual(len(at.exception), 0)
                self.assertEqual(len(at.error), 0)
                self.assertEqual([item.value for item in at.text_area if item.label == 'Copy & Paste'], ['再試行成功'])
                self.assertEqual([c.args[1] for c in opener.call_args_list], ['gemini-3.8-flash'] * 2)
                sleep.assert_called_once_with(2)

    def test_both_modes_show_safe_errors(self):
        for mode in [0, 1]:
            for error, expected in [
                (DummyError(code=429, details=[{'retryDelay': '12.2s'}]), '約13秒後'),
                (DummyError('API_KEY_INVALID SECRET_KEY internal_metadata'), 'APIキー'),
                (ConnectionError('SECRET_KEY internal_metadata'), '通信'),
                (TimeoutError('SECRET_KEY internal_metadata'), '時間'),
                (DummyError(code=404), 'モデル'),
                (DummyError(code=503), '一時的'),
                (DummyError(), '生成に失敗'),
            ]:
                with self.subTest(mode=mode, expected=expected), patch('gemini_client.make_client'), \
                        patch('gemini_client.open_stream', side_effect=error), patch('gemini_retry.sleep'):
                    at = run_generation(mode)
                    self.assertEqual(len(at.exception), 0)
                    self.assertEqual(len(at.error), 1)
                    self.assertIn(expected, at.error[0].value)
                    self.assertNotIn('SECRET_KEY', at.error[0].value)
                    self.assertNotIn('internal_metadata', at.error[0].value)
                    self.assertNotIn('DUMMY_API_KEY', at.error[0].value)
                    self.assertFalse(any(item.label == 'Copy & Paste' for item in at.text_area))

    def test_model_selector_lists_only_current_models(self):
        at = AppTest.from_file(APP_PATH).run()
        options = at.sidebar.selectbox[0].options
        self.assertEqual(len(options), 4)
        self.assertIn('おまかせ', options[0])
        for retired in ['1.5', '3.0', '2.5', '最新版']:
            self.assertFalse(any(retired in option for option in options))

    def test_result_survives_rerun_after_other_input_changes(self):
        for mode in [0, 1]:
            with self.subTest(mode=mode), patch('gemini_client.make_client'), \
                    patch('gemini_client.open_stream', return_value=('残る結果', iter([]))):
                at = run_generation(mode)
                key = 'new_symptoms' if mode == 0 else 'plan_clinical_note'
                at.text_area(key=key).set_value('あとから入力').run()
                self.assertEqual([item.value for item in at.text_area if item.label == 'Copy & Paste'], ['残る結果'])
                self.assertTrue(any('前回生成分' in item.value for item in at.subheader))

    def open_plan(self):
        at = AppTest.from_file(APP_PATH).run()
        at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[1]).run()
        return at

    def top_tab_labels(self, at):
        return [tab.label for tab in at.tabs if tab.label[0] in '①②③④⑤⑥⑦⑧⑨']

    def test_plan_mode_has_part_tabs_and_no_patient_id(self):
        at = self.open_plan()
        self.assertEqual(self.top_tab_labels(at), ['① 基本情報', '② 部位1：頸部（右）', '③ 生活・所見', '④ 生成'])
        self.assertFalse(any('患者ID' in item.label for item in at.text_input))

    def test_three_parts_add_tabs_and_go_into_one_prompt(self):
        at = self.open_plan()
        at.radio(key='plan_part_count').set_value(3).run()
        at.selectbox(key='plan_joint').set_value('膝関節')
        at.selectbox(key='plan_p2_joint').set_value('膝関節')
        at.selectbox(key='plan_p2_side').set_value('左')
        at.selectbox(key='plan_p3_joint').set_value('足関節').run()
        self.assertEqual(self.top_tab_labels(at), [
            '① 基本情報', '② 部位1：膝関節（右）', '③ 部位2：膝関節（左）', '④ 部位3：足関節（右）', '⑤ 生活・所見', '⑥ 生成'])
        # 右膝と左膝は別々のキーなので、片方の入力がもう片方に入らない
        at.checkbox(key='plan_膝関節_rom_0_positive').check().run()
        self.assertFalse(at.checkbox(key='plan_p2_膝関節_rom_0_positive').value)
        at.text_input(key='plan_disease_name').set_value('右膝テスト')
        at.text_input(key='plan_p2_disease_name').set_value('左膝テスト')
        at.sidebar.text_input[0].set_value('DUMMY_API_KEY')
        at.button(key='plan_generate').click().run()
        self.assertTrue(any('部位3の傷病名' in w.value for w in at.warning))
        with patch('gemini_client.make_client'), patch('gemini_client.open_stream', return_value=('ok', iter([]))) as opener:
            at.text_input(key='plan_p3_disease_name').set_value('足関節テスト')
            at.button(key='plan_generate').click().run()
            prompt = opener.call_args.args[2]
        for text in ['■部位1：右膝関節', '■部位2：左膝関節', '■部位3：右足関節', '右膝テスト', '左膝テスト', '足関節テスト', '3部位あります']:
            self.assertIn(text, prompt)
        self.assertIn('・屈曲：制限あり', prompt.split('■部位2')[0])
        self.assertNotIn('・屈曲：制限あり', prompt.split('■部位2')[1])

    def test_reducing_part_count_drops_extra_parts_from_prompt(self):
        at = self.open_plan()
        at.radio(key='plan_part_count').set_value(2).run()
        at.text_input(key='plan_p2_disease_name').set_value('部位2テスト').run()
        at.radio(key='plan_part_count').set_value(1).run()
        at.text_input(key='plan_disease_name').set_value('部位1テスト')
        at.sidebar.text_input[0].set_value('DUMMY_API_KEY')
        with patch('gemini_client.make_client'), patch('gemini_client.open_stream', return_value=('ok', iter([]))) as opener:
            at.button(key='plan_generate').click().run()
            prompt = opener.call_args.args[2]
        self.assertNotIn('部位2テスト', prompt)
        self.assertIn('■対象部位', prompt)

    def test_special_test_entries_split_sides(self):
        import app
        neck = app.special_test_entries('頸部', '該当なし', ['Spurling test', 'Lhermitte徴候'])
        self.assertEqual(neck, [('Spurling test（右）', '0_右', 'Spurling test'), ('Spurling test（左）', '0_左', 'Spurling test'),
                                ('Lhermitte徴候', '1', 'Lhermitte徴候')])
        self.assertEqual(app.special_test_entries('膝関節', '右', ['Lachman test']), [('Lachman test', '0', 'Lachman test')])
        self.assertEqual([e[0] for e in app.special_test_entries('膝関節', '両側', ['Lachman test'])],
                         ['Lachman test（右）', 'Lachman test（左）'])

    def test_neck_spurling_right_side_reaches_prompt(self):
        at = self.open_plan()
        at.text_input(key='plan_disease_name').set_value('頸椎症性神経根症テスト')
        at.selectbox(key='plan_頸部_special_result_0_右').set_value('陽性').run()
        self.assertEqual(at.selectbox(key='plan_頸部_special_result_0_左').value, '未実施')
        at.sidebar.text_input[0].set_value('DUMMY_API_KEY')
        with patch('gemini_client.make_client'), patch('gemini_client.open_stream', return_value=('ok', iter([]))) as opener:
            at.button(key='plan_generate').click().run()
            prompt = opener.call_args.args[2]
        self.assertIn('・Spurling test（右）：陽性', prompt)
        self.assertNotIn('Spurling test（左）', prompt)

    def test_special_tests_send_only_performed_results(self):
        results = {
            'Lachman test': {'result': '陽性', 'note': '終末感なし'},
            'McMurray test': {'result': '未実施', 'note': ''},
            'Thessaly test': {'result': '陰性', 'note': ''},
        }
        import app
        self.assertEqual(app.format_special_results(results),
                         '・Lachman test：陽性（終末感なし）\n・Thessaly test：陰性\n・上記以外のテストは未実施')
        self.assertEqual(app.format_special_results({'A': {'result': '未実施', 'note': ''}}), '・すべて未実施')
        self.assertEqual(app.format_special_results({'A': {'result': '陰性', 'note': ''}}), '・A：陰性')

    def test_new_patient_prompt_includes_onset_date(self):
        import datetime
        with patch('gemini_client.make_client'), patch('gemini_client.open_stream', return_value=('ok', iter([]))) as opener:
            at = AppTest.from_file(APP_PATH).run()
            at.sidebar.text_input[0].set_value('DUMMY_API_KEY')
            at.text_input(key='new_diagnosis').set_value('テスト傷病名')
            at.date_input(key='new_onset_date').set_value(datetime.date(2026, 1, 10))
            at.button(key='new_generate').click().run()
            self.assertIn('2026年01月10日', opener.call_args.args[2])


if __name__ == '__main__':
    unittest.main()
