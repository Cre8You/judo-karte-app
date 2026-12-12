import unittest

from evaluation_config import JOINT_CONFIG, ROM_FACTORS, SIDED_SPECIAL_TESTS, SPECIAL_TEST_HELP


class EvaluationConfigTest(unittest.TestCase):
    def test_every_joint_has_required_sections(self):
        required = {"diseases", "rom", "mmt", "sensory", "special_tests"}
        for joint, config in JOINT_CONFIG.items():
            self.assertTrue(required.issubset(config), joint)
            for key in required:
                self.assertGreater(len(config[key]), 0, f"{joint}: {key}")

    def test_every_joint_supports_custom_disease(self):
        for joint, config in JOINT_CONFIG.items():
            self.assertIn("その他", config["diseases"], joint)

    def test_rom_factors_match_initial_spec(self):
        self.assertEqual(ROM_FACTORS, ["疼痛", "筋性", "軟部組織性", "骨性"])


    def test_existing_special_tests_keep_their_order(self):
        # 入力はテストの並び順（番号）で保存しているため、以前からあるテストは先頭のまま動かさない。
        original = {
            "頸部": ["Spurling test", "頸椎牽引テスト", "ULTT", "Jackson compression test"],
            "肩関節": ["Neer test", "Hawkins-Kennedy test", "Empty Can test", "Drop Arm test", "Apprehension test", "Speed test"],
            "肘関節・前腕": ["Cozen test", "Mill test", "Maudsley test", "外反ストレステスト", "内反ストレステスト"],
            "手関節": ["Finkelstein test", "Phalen test", "Tinel sign", "Watson test", "TFCC圧迫テスト"],
            "手指": ["母指外反ストレステスト", "Elson test", "Bunnell-Littler test", "Tinel sign", "Allen test"],
            "胸腰部": ["SLR", "Slump test", "大腿神経伸張テスト", "Kemp test", "仙腸関節誘発テスト"],
            "股関節": ["FABER test", "FADIR test", "Scour test", "Thomas test", "Trendelenburg test"],
            "膝関節": ["Lachman test", "前方引き出しテスト", "後方引き出しテスト", "外反ストレステスト", "内反ストレステスト", "McMurray test", "Thessaly test", "膝蓋骨不安感テスト"],
            "足関節": ["前方引き出しテスト", "Talar Tilt test", "Squeeze test", "外旋ストレステスト", "Thompson test"],
            "足部・足趾": ["Windlass test", "Mulder test", "Navicular Drop test", "足根管部Tinel sign", "中足部回旋ストレステスト"],
        }
        for joint, tests in original.items():
            self.assertEqual(JOINT_CONFIG[joint]["special_tests"][:len(tests)], tests, joint)

    def test_special_tests_are_unique_and_have_help(self):
        for joint, config in JOINT_CONFIG.items():
            tests = config["special_tests"]
            self.assertEqual(len(tests), len(set(tests)), joint)
            for test in tests:
                self.assertIn("【方法】", SPECIAL_TEST_HELP.get(test, ""), f"{joint}: {test}")
                self.assertIn("【陽性】", SPECIAL_TEST_HELP[test], f"{joint}: {test}")


    def test_sided_tests_exist_in_joint_lists(self):
        for joint, tests in SIDED_SPECIAL_TESTS.items():
            for test in tests:
                self.assertIn(test, JOINT_CONFIG[joint]["special_tests"], f"{joint}: {test}")
        # 正中で行うテストは左右に分けない
        for midline in ["叩打痛（棘突起）", "Valsalva test", "Prone instability test"]:
            self.assertNotIn(midline, SIDED_SPECIAL_TESTS["胸腰部"])
        self.assertNotIn("Lhermitte徴候", SIDED_SPECIAL_TESTS["頸部"])


if __name__ == "__main__":
    unittest.main()
