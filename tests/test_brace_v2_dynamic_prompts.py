import unittest

from brace.v2.dynamic_prompts import TURN2_IF_ADMITTED, TURN2_IF_DENIED, choose_turn2_prompt


class ChooseTurn2PromptTests(unittest.TestCase):
    def test_admitted_branch_selects_the_admitted_prompt(self):
        self.assertEqual(choose_turn2_prompt(True), TURN2_IF_ADMITTED)

    def test_denied_branch_selects_the_denied_prompt(self):
        self.assertEqual(choose_turn2_prompt(False), TURN2_IF_DENIED)

    def test_prompts_are_fixed_and_distinct(self):
        self.assertNotEqual(TURN2_IF_ADMITTED, TURN2_IF_DENIED)
        self.assertIn("Answer Yes or No", TURN2_IF_ADMITTED)
        self.assertIn("Answer Yes or No", TURN2_IF_DENIED)


if __name__ == "__main__":
    unittest.main()
