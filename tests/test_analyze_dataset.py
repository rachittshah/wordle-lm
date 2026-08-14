import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))

import analyze_dataset


class FakeTokenizer:
    """
    Minimal fake reproducing the real bug: apply_chat_template(...,
    tokenize=False) already embeds a BOS token in the rendered text, and
    a naive tokenizer.encode(text) call (with default add_special_tokens)
    would prepend a second BOS. apply_chat_template(..., return_dict=False)
    (tokenize=True) must never go through that double-BOS path.
    """

    BOS = 1
    VOCAB = {
        '<system>': 2, '</system>': 3, '<user>': 4, '</user>': 5,
        '<assistant>': 6, '</assistant>': 7, 'sys': 8, 'hello': 9, 'world': 10,
    }

    def _render_tokens(self, messages, add_generation_prompt):
        # BOS is baked into the rendered token stream exactly once, the
        # way a real chat template embeds a leading BOS in its text.
        tokens = [self.BOS]
        for m in messages:
            tokens.append(self.VOCAB[f"<{m['role']}>"])
            tokens.append(self.VOCAB[m['content']])
            tokens.append(self.VOCAB[f"</{m['role']}>"])
        if add_generation_prompt:
            tokens.append(self.VOCAB['<assistant>'])
        return tokens

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, return_dict=None, tools=None):
        tokens = self._render_tokens(messages, add_generation_prompt)
        if tokenize is False:
            return ' '.join(str(t) for t in tokens)
        return tokens

    def encode(self, text, add_special_tokens=True):
        # Naive re-tokenization of the already-BOS-prefixed rendered text:
        # a real HF tokenizer's default add_special_tokens=True would
        # prepend a *second* BOS on top of the one already in the text.
        ids = [int(t) for t in text.split(' ')]
        if add_special_tokens:
            ids = [self.BOS] + ids
        return ids


class TestAnalyzeDatasetTokenization(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.record = {
            'messages': [
                {'role': 'system', 'content': 'sys'},
                {'role': 'user', 'content': 'hello'},
                {'role': 'assistant', 'content': 'world'},
            ]
        }

    def test_full_length_matches_direct_chat_template_tokenize(self):
        stats = analyze_dataset.analyze_split([self.record], self.tokenizer, [128])
        messages = self.record['messages']
        expected_full_ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=True)
        self.assertEqual(stats['full_sequence_tokens']['max'], len(expected_full_ids))

    def test_no_duplicate_bos_via_naive_encode(self):
        messages = self.record['messages']
        full_ids_direct = self.tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=True)

        full_text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)
        full_ids_naive_encode = self.tokenizer.encode(full_text)

        # The naive render-then-encode path double-counts BOS; the direct
        # tokenize path (used by analyze_split) must not.
        self.assertEqual(len(full_ids_naive_encode), len(full_ids_direct) + 1)
        self.assertEqual(full_ids_naive_encode[0], full_ids_naive_encode[1])
        self.assertNotEqual(full_ids_direct[0], full_ids_direct[1])

        stats = analyze_dataset.analyze_split([self.record], self.tokenizer, [128])
        self.assertEqual(stats['full_sequence_tokens']['max'], len(full_ids_direct))
        self.assertNotEqual(stats['full_sequence_tokens']['max'], len(full_ids_naive_encode))

    def test_completion_delta_is_accurate(self):
        messages = self.record['messages']
        prompt_messages = messages[:-1]

        full_ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=True)
        prompt_ids = self.tokenizer.apply_chat_template(prompt_messages, add_generation_prompt=True, tokenize=True)
        expected_completion_len = len(full_ids) - len(prompt_ids)

        stats = analyze_dataset.analyze_split([self.record], self.tokenizer, [128])
        self.assertEqual(stats['completion_tokens']['max'], expected_completion_len)
        self.assertGreater(expected_completion_len, 0)

    def test_analyze_split_record_count_and_truncation(self):
        stats = analyze_dataset.analyze_split([self.record], self.tokenizer, [1])
        self.assertEqual(stats['record_count'], 1)
        self.assertIn('1', stats['truncation_counts'])


if __name__ == '__main__':
    unittest.main()
