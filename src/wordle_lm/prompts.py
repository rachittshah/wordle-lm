SYSTEM_PROMPT = (
    "You are playing classic Wordle. The secret target is a single "
    "lowercase five-letter English word. Each guess must also be a "
    "lowercase five-letter English word. After each guess you receive "
    "feedback as a 5-character string using B, Y, and G for each letter "
    "position, in order:\n"
    "  G (Green): the letter is correct and in the correct position.\n"
    "  Y (Yellow): the letter is in the word but in the wrong position.\n"
    "  B (Black/Gray): the letter is not in the word at this position "
    "(accounting for duplicate letters already matched elsewhere).\n"
    "You have at most six guesses to find the target word. Respond with "
    "exactly one lowercase five-letter word and nothing else."
)


class PromptBuilder:
    """
    Build Wordle game prompts.

    Two modes:
    1. raw-history: No target word, pure game history
    2. candidate-assisted: Includes remaining candidate solutions
    """

    def __init__(self, mode='raw-history'):
        """
        Initialize prompt builder.

        Args:
            mode: 'raw-history' or 'candidate-assisted'
        """
        if mode not in ('raw-history', 'candidate-assisted'):
            raise ValueError(f"Invalid mode: {mode}")
        self.mode = mode

    def build_prompt(self, guesses, feedbacks, candidates=None, include_next=False):
        """
        Build prompt from game history.

        Args:
            guesses: List of guesses made
            feedbacks: List of feedback patterns
            candidates: List of remaining candidates (required for candidate-assisted mode)
            include_next: If True, ask for next guess; otherwise just show history

        Returns:
            String prompt
        """
        if len(guesses) != len(feedbacks):
            raise ValueError("guesses and feedbacks must have same length")

        if self.mode == 'candidate-assisted' and candidates is None:
            raise ValueError("candidates required for candidate-assisted mode")

        lines = []
        lines.append("# Wordle Game")
        lines.append("")

        for i, (guess, feedback) in enumerate(zip(guesses, feedbacks), 1):
            lines.append(f"Turn {i}: {guess} -> {feedback}")

        lines.append("")

        if self.mode == 'candidate-assisted':
            sorted_candidates = sorted(candidates)
            if len(candidates) <= 32:
                lines.append(f"Remaining candidates ({len(candidates)}): {', '.join(sorted_candidates)}")
            else:
                lines.append(f"Remaining candidates: {len(candidates)} words")
                lines.append(f"Top 10: {', '.join(sorted_candidates[:10])}")
            lines.append("")

        if include_next:
            lines.append("Next guess: ")

        return '\n'.join(lines)

    def build_raw_history_prompt(self, guesses, feedbacks, include_next=False):
        """
        Build raw-history prompt (no candidates, no target).

        Args:
            guesses: List of guesses made
            feedbacks: List of feedback patterns
            include_next: If True, ask for next guess

        Returns:
            String prompt
        """
        return self.build_prompt(guesses, feedbacks, include_next=include_next)

    def build_candidate_assisted_prompt(self, guesses, feedbacks, candidates, include_next=False):
        """
        Build candidate-assisted prompt (includes candidates).

        Args:
            guesses: List of guesses made
            feedbacks: List of feedback patterns
            candidates: List of remaining candidates
            include_next: If True, ask for next guess

        Returns:
            String prompt
        """
        return self.build_prompt(guesses, feedbacks, candidates=candidates, include_next=include_next)
