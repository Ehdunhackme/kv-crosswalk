import unittest

from direct.id_guard import check_identifier


class IdentifierGuardTests(unittest.TestCase):
    def setUp(self):
        self.doc = "North: ABC-DEF-12. South: ABC-DEG-12."

    def test_present_includes_wrong_depot(self):
        self.assertEqual(check_identifier(self.doc, "ABC-DEG-12"), ("present", "ABC-DEG-12"))

    def test_unique_character_repair(self):
        self.assertEqual(check_identifier(self.doc, "ABC-DXF-12"), ("one_edit", "ABC-DEF-12"))

    def test_ambiguous_neighbor_and_text(self):
        for output in ("ABC-DEZ-12", "likely ABC-DEF-12"):
            self.assertEqual(check_identifier(self.doc, output), ("unresolved", output))
