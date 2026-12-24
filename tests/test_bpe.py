import json
import unittest

from bpe import BPETokenizer


class BPETokenizerTests(unittest.TestCase):
    def test_learns_pair_counts_with_deterministic_ties(self):
        tokenizer = BPETokenizer.from_text("ababcdcd", 257)
        self.assertEqual(tokenizer.merges, ((ord("a"), ord("b")),))
        self.assertEqual(tokenizer.encode("ab cd"), [256, 32, 99, 100])
        self.assertEqual(BPETokenizer.from_text("abc", 300).vocab_size, 256)

    def test_applies_higher_priority_merge_before_earlier_position(self):
        tokenizer = BPETokenizer([(97, 98), (98, 97)])
        self.assertEqual(tokenizer.encode("bab"), [98, 256])
        self.assertEqual(tokenizer.encode("abab"), [256, 256])

    def test_round_trips_unicode_and_restores_merge_order(self):
        tokenizer = BPETokenizer.from_text("café café café café", 270)
        state = json.loads(json.dumps(tokenizer.to_state()))
        restored = BPETokenizer(state["merges"])
        for text in ("", "café café", "雪🙂", " spaces\tand\r\nlines "):
            with self.subTest(text=text):
                self.assertEqual(restored.encode(text), tokenizer.encode(text))
                self.assertEqual(restored.decode(restored.encode(text)), text)

    def test_decodes_incomplete_utf8_for_display(self):
        tokenizer = BPETokenizer([])
        with self.assertRaises(UnicodeDecodeError):
            tokenizer.decode([0xC3])
        self.assertEqual(tokenizer.decode([0xC3], errors="replace"), "\ufffd")
        with self.assertRaises(ValueError):
            tokenizer.decode([-1])
