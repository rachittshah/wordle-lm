import unittest
import sys
from pathlib import Path

# Add src to path so we can import wordle_lm
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm import validate_word, score, encode_pattern, decode_pattern


class TestValidation(unittest.TestCase):
    def test_valid_word(self):
        validate_word('hello')
        validate_word('eerie')
        validate_word('aaaaa')

    def test_invalid_length(self):
        with self.assertRaises(ValueError):
            validate_word('hi')
        with self.assertRaises(ValueError):
            validate_word('hello!')

    def test_invalid_case(self):
        with self.assertRaises(ValueError):
            validate_word('Hello')
        with self.assertRaises(ValueError):
            validate_word('HELLO')

    def test_invalid_characters(self):
        with self.assertRaises(ValueError):
            validate_word('hell0')
        with self.assertRaises(ValueError):
            validate_word('hel-lo')

    def test_non_string(self):
        with self.assertRaises(TypeError):
            validate_word(12345)


class TestScoring(unittest.TestCase):
    def test_exact_match(self):
        result = score('hello', 'hello')
        self.assertEqual(result, 'GGGGG')

    def test_all_wrong(self):
        result = score('abcde', 'fghij')
        self.assertEqual(result, 'BBBBB')

    def test_eerie_geese(self):
        result = score('eerie', 'geese')
        self.assertEqual(result, 'YGBBG')

    def test_eerie_speed(self):
        result = score('eerie', 'speed')
        self.assertEqual(result, 'YYBBB')

    def test_vivid_civic(self):
        result = score('vivid', 'civic')
        self.assertEqual(result, 'BGGGB')

    def test_duplicate_handling(self):
        # Guess has 3 e's, target has 1 e
        result = score('eerie', 'abcde')
        # Position 5: e matches e (GREEN)
        # Positions 1,2: e's have no match (only 1 e in target, already used)
        self.assertEqual(result, 'BBBBG')

    def test_yellow_over_green_priority(self):
        # ROBOT vs FLOOR
        # Position 1: R vs F - no match
        # Position 2: O vs L - no match
        # Position 3: B vs O - no match
        # Position 4: O vs O - GREEN
        # Position 5: T vs R - no match
        result = score('robot', 'floor')
        # After pass 1: ___G_
        # Pass 2: R at pos 1 (R in FLOOR at pos 5) -> YELLOW
        #         O at pos 2 (O in FLOOR at pos 3) -> YELLOW
        #         B at pos 3 (not in FLOOR) -> BLACK
        #         T at pos 5 (not in FLOOR) -> BLACK
        self.assertEqual(result, 'YYBGB')


class TestPatternEncoding(unittest.TestCase):
    def test_encode_all_black(self):
        result = encode_pattern('BBBBB')
        self.assertEqual(result, 0)

    def test_encode_all_green(self):
        result = encode_pattern('GGGGG')
        self.assertEqual(result, 242)

    def test_encode_mixed_ygbbg(self):
        result = encode_pattern('YGBBG')
        # Y(1)G(2)B(0)B(0)G(2) = 12002 in base 3
        # = 1*81 + 2*27 + 0*9 + 0*3 + 2*1 = 81 + 54 + 2 = 137
        self.assertEqual(result, 137)

    def test_encode_bgggb(self):
        result = encode_pattern('BGGGB')
        # B(0)G(2)G(2)G(2)B(0) = 02220 in base 3
        # = 0*81 + 2*27 + 2*9 + 2*3 + 0*1 = 54 + 18 + 6 = 78
        self.assertEqual(result, 78)

    def test_encode_yybbb(self):
        result = encode_pattern('YYBBB')
        # Y(1)Y(1)B(0)B(0)B(0) = 11000 in base 3
        # = 1*81 + 1*27 + 0*9 + 0*3 + 0*1 = 81 + 27 = 108
        self.assertEqual(result, 108)


class TestPatternDecoding(unittest.TestCase):
    def test_decode_all_black(self):
        result = decode_pattern(0)
        self.assertEqual(result, 'BBBBB')

    def test_decode_all_green(self):
        result = decode_pattern(242)
        self.assertEqual(result, 'GGGGG')

    def test_decode_137(self):
        result = decode_pattern(137)
        self.assertEqual(result, 'YGBBG')

    def test_decode_78(self):
        result = decode_pattern(78)
        self.assertEqual(result, 'BGGGB')

    def test_decode_108(self):
        result = decode_pattern(108)
        self.assertEqual(result, 'YYBBB')


class TestEncodingRoundtrip(unittest.TestCase):
    def test_all_patterns_roundtrip(self):
        for pattern_id in range(243):
            pattern = decode_pattern(pattern_id)
            encoded = encode_pattern(pattern)
            self.assertEqual(encoded, pattern_id,
                           f"Roundtrip failed for ID {pattern_id}: "
                           f"{pattern} -> {encoded}")

    def test_specific_roundtrips(self):
        test_patterns = ['BGGGB', 'YGBBG', 'YYBBB', 'GGGGG', 'BBBBB']
        for pattern in test_patterns:
            encoded = encode_pattern(pattern)
            decoded = decode_pattern(encoded)
            self.assertEqual(decoded, pattern,
                           f"Roundtrip failed for {pattern}")


if __name__ == '__main__':
    unittest.main()
