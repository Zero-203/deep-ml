import math

class Ngram_model:
    def __init__(self, n: int = 6, alpha: float = 1.0, pad: str = "\\"):
        self.n = n
        self.alpha = alpha          # Laplace smoothing constant
        self.pad = pad              # special padding character for sequence starts
        self.context_len = max(0, n - 1)

        # prefix/context -> { next_char: count }
        self.counts = {}
        self.vocab = {pad}
        self.vocab_size = 1

    def _pad_context(self, text: str) -> str:
        """Return the last context_len chars, left-padded with the pad character."""
        if self.context_len == 0:
            return ""
        if len(text) >= self.context_len:
            return text[-self.context_len:]
        return self.pad * (self.context_len - len(text)) + text

    def train(self, text: str):
        self.vocab = set(text)
        self.vocab.add(self.pad)
        self.vocab_size = len(self.vocab)

        self.counts = {}
        padded = self.pad * self.context_len + text

        for i in range(self.context_len, len(padded)):
            context = padded[i - self.context_len:i] if self.context_len else ""
            next_char = padded[i]

            self.counts.setdefault(context, {})
            self.counts[context][next_char] = (
                self.counts[context].get(next_char, 0) + 1
            )

        return self

    def predict(self, text: str) -> float:
        """
        Return log P(last character of text | previous context).
        Uses Laplace smoothing so the probability is never zero.
        """

        context = self._pad_context(text[:-1])
        next_char = text[-1]

        next_counts = self.counts.get(context, {})
        total = sum(next_counts.values())
        count = next_counts.get(next_char, 0)

        # Laplace smoothing:
        # P(c | prefix) = (count(prefix, c) + alpha) /
        #                 (count(prefix) + alpha * vocab_size)
        prob = (count + self.alpha) / (
            total + self.alpha * self.vocab_size
        )

        return math.log(prob)


def train(text: str):
    """Train and return an N-gram model."""
    model = Ngram_model()
    model.train(text)
    return model


def logprob(model, seq: str):
    """One natural-log probability per character of seq."""
    return [model.predict(seq[:i + 1]) for i in range(len(seq))]