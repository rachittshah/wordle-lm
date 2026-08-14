import hashlib
import importlib.util
import time
from collections import deque

from .prompts import PromptBuilder, SYSTEM_PROMPT

# Diagnostics retention modes for MlxWordlePolicy.diagnostics.
DIAGNOSTICS_FULL = 'full'
DIAGNOSTICS_NONE = 'none'
DIAGNOSTICS_BOUNDED = 'bounded'

# Availability is detected via find_spec (no import) so that importing this
# module with fakes injected never triggers an mlx_lm import; the real
# mlx_lm/sample_utils modules are only imported inside _load_mlx_backend,
# which runs solely when constructing a real (non-fake) backend.
def _mlx_lm_available():
    try:
        return (
            importlib.util.find_spec('mlx_lm') is not None
            and importlib.util.find_spec('mlx_lm.sample_utils') is not None
        )
    except ImportError:
        return False


MLX_AVAILABLE = _mlx_lm_available()


def _load_mlx_backend():
    """Import and return the mlx_lm entry points, only called when needed."""
    from mlx_lm import load as mlx_load
    from mlx_lm import generate as mlx_generate
    from mlx_lm.sample_utils import make_sampler as mlx_make_sampler
    return mlx_load, mlx_generate, mlx_make_sampler


class _NullDiagnostics:
    """A write-only sink used when diagnostics_retention='none': appends are
    no-ops (nothing is retained), but len() stays a well-defined 0 so callers
    that only check `len(policy.diagnostics)` do not break."""

    def append(self, _entry):
        pass

    def __len__(self):
        return 0

    def __iter__(self):
        return iter(())

    def __getitem__(self, index):
        raise IndexError("diagnostics_retention='none': no diagnostics are retained")


class MlxWordlePolicy:
    """
    Raw-history, MLX-backed Wordle policy.

    Loads a model/tokenizer once (or accepts injected fakes for unit
    testing) and, for each turn, builds exactly the same
    SYSTEM_PROMPT + raw-history user prompt used at training time,
    applies the model's chat template with add_generation_prompt=True,
    and greedily decodes at temp=0 for at most `max_new_tokens` tokens.

    The returned guess is the *stripped* raw generation only: no
    lowercasing, no regex salvage, no truncation to 5 characters. Any
    cleanup of malformed output is the responsibility of the caller
    (e.g. GameRunner's status classification), never this policy.
    """

    def __init__(self, model_path=None, adapter_path=None, mode='raw-history',
                 max_new_tokens=8, temp=0.0, model=None, tokenizer=None,
                 generate_fn=None, enable_cache=False,
                 diagnostics_retention=DIAGNOSTICS_FULL, diagnostics_max_entries=None):
        if mode != 'raw-history':
            raise ValueError(
                "MlxWordlePolicy only supports 'raw-history' mode; "
                "candidate-assisted decoding must use a separate policy"
            )
        if enable_cache and temp != 0.0:
            raise ValueError(
                f"enable_cache requires temp=0.0 (exact decision caching is only sound "
                f"for deterministic greedy decoding); got temp={temp!r}"
            )
        if diagnostics_retention not in (DIAGNOSTICS_FULL, DIAGNOSTICS_NONE, DIAGNOSTICS_BOUNDED):
            raise ValueError(f"Unknown diagnostics_retention: {diagnostics_retention!r}")
        if diagnostics_retention == DIAGNOSTICS_BOUNDED and not diagnostics_max_entries:
            raise ValueError("diagnostics_max_entries is required when diagnostics_retention='bounded'")

        self.mode = mode
        self.max_new_tokens = max_new_tokens
        self.temp = temp
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.prompt_builder = PromptBuilder(mode=mode)

        self.diagnostics_retention = diagnostics_retention
        if diagnostics_retention == DIAGNOSTICS_FULL:
            self.diagnostics = []
        elif diagnostics_retention == DIAGNOSTICS_BOUNDED:
            self.diagnostics = deque(maxlen=diagnostics_max_entries)
        else:
            self.diagnostics = _NullDiagnostics()

        self.enable_cache = enable_cache
        self._cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

        if model is not None or tokenizer is not None:
            if model is None or tokenizer is None:
                raise ValueError("model and tokenizer must both be provided together")
            self.model = model
            self.tokenizer = tokenizer
        else:
            if not MLX_AVAILABLE:
                raise ImportError(
                    "mlx_lm is not installed; install it or inject a fake "
                    "model/tokenizer for testing"
                )
            if not model_path:
                raise ValueError("model_path is required when model/tokenizer are not injected")
            mlx_load, _, _ = _load_mlx_backend()
            load_kwargs = {}
            if adapter_path:
                load_kwargs['adapter_path'] = adapter_path
            self.model, self.tokenizer = mlx_load(model_path, **load_kwargs)

        if generate_fn is not None:
            self._generate_fn = generate_fn
        else:
            if not MLX_AVAILABLE:
                raise ImportError(
                    "mlx_lm is not installed; install it or inject generate_fn for testing"
                )
            _, mlx_generate, mlx_make_sampler = _load_mlx_backend()
            sampler = mlx_make_sampler(temp=self.temp)

            def _generate_fn(model, tokenizer, text, max_tokens):
                return mlx_generate(model, tokenizer, text, max_tokens=max_tokens, sampler=sampler)

            self._generate_fn = _generate_fn

    def build_chat_prompt(self, guesses, feedbacks):
        """Build the exact SYSTEM_PROMPT + raw-history user prompt, chat-templated."""
        user_prompt = self.prompt_builder.build_raw_history_prompt(guesses, feedbacks)
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': user_prompt},
        ]
        chat_text = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        return user_prompt, chat_text

    def _cache_key(self, chat_text):
        prompt_sha256 = hashlib.sha256(chat_text.encode('utf-8')).hexdigest()
        return (prompt_sha256, self.max_new_tokens, self.temp, id(self.model), id(self.tokenizer))

    def generate_with_record(self, guesses, feedbacks):
        """
        Produce the next guess from full game history, returning a
        structured generation record (dict) rather than just the guess.

        The record contains the byte-for-byte raw model generation, its
        stripped form, elapsed decode time, a hash identifying the exact
        chat prompt/decode settings/model instance, and cache-hit status.
        Exact decision caching (temp=0 only, see __init__'s enable_cache)
        is applied here: an identical (chat prompt, max_new_tokens, temp,
        model/tokenizer instance) call is only ever generated once.
        """
        user_prompt, chat_text = self.build_chat_prompt(guesses, feedbacks)
        prompt_sha256 = hashlib.sha256(chat_text.encode('utf-8')).hexdigest()
        cache_key = self._cache_key(chat_text)

        cache_hit = False
        if self.enable_cache and cache_key in self._cache:
            cache_hit = True
            self.cache_hits += 1
            raw_output, stripped, elapsed = self._cache[cache_key]
        else:
            t0 = time.perf_counter()
            raw_output = self._generate_fn(self.model, self.tokenizer, chat_text, self.max_new_tokens)
            elapsed = time.perf_counter() - t0
            stripped = raw_output.strip()
            if self.enable_cache:
                self.cache_misses += 1
                self._cache[cache_key] = (raw_output, stripped, elapsed)

        record = {
            'turn': len(guesses),
            'user_prompt': user_prompt,
            'chat_prompt': chat_text,
            'prompt_sha256': prompt_sha256,
            'raw_output': raw_output,
            'stripped_output': stripped,
            'outer_whitespace_changed': raw_output != stripped,
            'elapsed_s': elapsed,
            'max_new_tokens': self.max_new_tokens,
            'temp': self.temp,
            'cache_hit': cache_hit,
            'cache_enabled': self.enable_cache,
        }
        self.diagnostics.append(record)
        return record

    def select_guess(self, guesses, feedbacks, candidates=None, allowed_guesses=None):
        """
        Produce the next guess from full game history.

        Args:
            guesses: List of guesses made so far (this turn's history)
            feedbacks: List of feedback patterns so far
            candidates: Unused in raw-history mode (accepted for protocol parity)
            allowed_guesses: Unused in raw-history mode (accepted for protocol parity)

        Returns:
            The stripped raw model generation, exactly as produced.
        """
        record = self.generate_with_record(guesses, feedbacks)
        return record['stripped_output']

    def propose_guess(self, guesses, feedbacks, candidates=None, allowed_guesses=None):
        """
        Structured-provenance counterpart to `select_guess`: same generation
        (and, when enabled, the same cache), but returns a `StudentProposal`
        carrying byte-for-byte raw output, stripped/classified output, and
        the full generation record, for DAgger collection.
        """
        from .rollouts import StudentProposal, PROPOSAL_SOURCE_STRUCTURED_GENERATION

        record = self.generate_with_record(guesses, feedbacks)
        return StudentProposal(
            stripped_output=record['stripped_output'],
            classified_output=record['stripped_output'],
            raw_output=record['raw_output'],
            raw_output_available=True,
            outer_whitespace_changed=record['outer_whitespace_changed'],
            proposal_source=PROPOSAL_SOURCE_STRUCTURED_GENERATION,
            generation_record=record,
        )

    @property
    def cache_stats(self):
        """Cache hit/miss/entry counters (all zero when enable_cache=False)."""
        return {
            'enabled': self.enable_cache,
            'hits': self.cache_hits,
            'misses': self.cache_misses,
            'entries': len(self._cache),
        }

    def __call__(self, candidates, allowed_guesses):
        """
        Legacy two-arg callable protocol. Since this policy has no way to
        recover full history from just candidates/allowed_guesses, it is
        only usable through GameRunner's history-aware policy protocol
        (select_guess); calling it directly with just two args is not
        supported.
        """
        raise TypeError(
            "MlxWordlePolicy requires full game history; use it via "
            "GameRunner's history-aware policy protocol (select_guess), "
            "not as a legacy two-arg callable"
        )
