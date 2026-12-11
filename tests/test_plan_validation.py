import datetime
import unittest

from plan_validation import validate_plan_inputs


def part(name="テスト用傷病名", onset=datetime.date(2026, 1, 10)):
    return {"disease_name": name, "onset_date": onset}


class PlanValidationTest(unittest.TestCase):
    rehab_start_date = datetime.date(2026, 1, 11)

    def test_valid_inputs_pass(self):
        self.assertIsNone(validate_plan_inputs([part()], self.rehab_start_date))
        self.assertIsNone(validate_plan_inputs([part(), part(), part()], self.rehab_start_date))

    def test_disease_name_remains_required(self):
        warning = validate_plan_inputs([part("")], self.rehab_start_date)
        self.assertEqual(warning, "傷病名を入力してください（『① 基本情報』タブ）")

    def test_rehab_start_date_cannot_precede_onset_date(self):
        warning = validate_plan_inputs([part()], datetime.date(2026, 1, 9))
        self.assertEqual(warning, "リハ開始日が発症日より前です。日付を確認してください")

    def test_multi_part_messages_name_the_part(self):
        self.assertEqual(validate_plan_inputs([part(), part("")], self.rehab_start_date),
                         "部位2の傷病名を入力してください（『① 基本情報』タブ）")
        self.assertEqual(validate_plan_inputs([part(), part(), part(onset=datetime.date(2026, 2, 1))], self.rehab_start_date),
                         "リハ開始日が部位3の発症日より前です。日付を確認してください")


if __name__ == "__main__":
    unittest.main()
