import unittest

from research.needle_audit import identifier_set, location


class RetrievalDiagnostics(unittest.TestCase):
    def test_uuid_key_echo_is_allowed_but_distractor_is_not(self):
        key = '11111111-1111-1111-1111-111111111111'
        value = 'aaaaaaaa-1111-1111-1111-111111111111'
        row = dict(question='What is the UUID for ' + key + '?', refs=[value])
        self.assertEqual(identifier_set(row, key + ' is ' + value.upper()), (1., False))
        self.assertEqual(identifier_set(row, value + ' or ' + value.replace('a', 'c')), (0., True))

    def test_retrieval_requires_complete_numbers_and_all_answers(self):
        row = dict(question='Give all codes', refs=['1234567', '7654321'])
        self.assertEqual(identifier_set(row, '12345678 and 7654321'), (0., False))
        self.assertEqual(identifier_set(row, '7654321, 1234567, 1234567'), (1., False))

    def test_placement_uses_bytes_and_marks_repeated_answers(self):
        doc = '\u00e9' * 60 + ' is: 1234567.' + 'a' * 50
        self.assertEqual(location(dict(doc=doc, refs=['1234567'])), 'late')
        self.assertEqual(location(dict(doc=doc * 2, refs=['1234567'])), 'ambiguous')
