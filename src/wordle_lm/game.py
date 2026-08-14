import re

VALID_FEEDBACK = frozenset('BYG')


def validate_feedback(feedback):
    """Validate that feedback is a 5-character string of B, Y, or G."""
    if not isinstance(feedback, str):
        raise TypeError(f"Feedback must be a string, got {type(feedback)}")
    if len(feedback) != 5:
        raise ValueError(f"Feedback must be 5 characters, got {len(feedback)}")
    if not all(c in VALID_FEEDBACK for c in feedback):
        raise ValueError(f"Feedback must contain only B, Y, G, got {feedback}")


def validate_word(word):
    """Validate that word is a lowercase 5-letter ASCII word."""
    if not isinstance(word, str):
        raise TypeError(f"Word must be a string, got {type(word)}")
    if len(word) != 5:
        raise ValueError(f"Word must be 5 letters, got {len(word)}")
    if not re.match(r'^[a-z]+$', word):
        raise ValueError(f"Word must be lowercase ASCII letters, got {word}")


def score(guess, target):
    """
    Compute Wordle feedback for a guess against a target word.

    Returns a string of length 5 with characters from 'B', 'Y', 'G':
    - 'G' (Green): exact match at this position
    - 'Y' (Yellow): letter in word but wrong position
    - 'B' (Black): letter not in word or all instances matched

    Handles duplicates correctly with two-pass algorithm.
    """
    validate_word(guess)
    validate_word(target)

    feedback = ['B'] * 5
    target_chars = list(target)

    # Pass 1: Mark exact matches
    for i in range(5):
        if guess[i] == target[i]:
            feedback[i] = 'G'
            target_chars[i] = None

    # Pass 2: Mark yellows for remaining positions
    for i in range(5):
        if feedback[i] == 'B':
            if guess[i] in target_chars:
                feedback[i] = 'Y'
                idx = target_chars.index(guess[i])
                target_chars[idx] = None

    return ''.join(feedback)


def encode_pattern(pattern):
    """
    Encode a pattern string (e.g., 'BGGGB') to an integer 0-242.

    Uses base-3 encoding where B=0, Y=1, G=2.
    """
    validate_feedback(pattern)
    mapping = {'B': 0, 'Y': 1, 'G': 2}
    result = 0
    for char in pattern:
        result = result * 3 + mapping[char]
    return result


def decode_pattern(pattern_id):
    """
    Decode a pattern integer 0-242 to a pattern string.

    Reverses the base-3 encoding from encode_pattern.
    """
    if not isinstance(pattern_id, int) or not (0 <= pattern_id <= 242):
        raise ValueError(f"Pattern ID must be 0-242, got {pattern_id}")

    mapping = {0: 'B', 1: 'Y', 2: 'G'}
    result = []
    for _ in range(5):
        result.append(mapping[pattern_id % 3])
        pattern_id //= 3

    return ''.join(reversed(result))
