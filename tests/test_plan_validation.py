import datetime
import unittest

from plan_validation import validate_plan_inputs


class PlanValidationTest(unittest.TestCase):
    def setUp(self):
        self.onset_date = datetime.date(2026, 1, 10)
        self.rehab_start_date = datetime.date(2026, 1, 11)

    def test_valid_inputs_pass(self):
        self.assertIsNone(validate_plan_inputs("テスト用傷病名", self.onset_date, self.rehab_start_date))

    def test_disease_name_remains_required(self):
        warning = validate_plan_inputs("", self.onset_date, self.rehab_start_date)
        self.assertIn("傷病名を入力してください", warning)

    def test_rehab_start_date_cannot_precede_onset_date(self):
        warning = validate_plan_inputs("テスト用傷病名", self.onset_date, datetime.date(2026, 1, 9))
        self.assertEqual(warning, "リハ開始日が発症日より前です。日付を確認してください")


if __name__ == "__main__":
    unittest.main()
