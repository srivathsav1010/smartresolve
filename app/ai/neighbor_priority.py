"""Local priority voting using training examples only."""
import numpy as np


class NeighborPriority:
    def __init__(self, baseline, vectorizer, matrix, labels):
        self.baseline = baseline
        self.classes_ = baseline.classes_
        self.vectorizer = vectorizer
        self.index = matrix.T.tocsr()
        self.votes = (np.asarray(labels)[:, None] == self.classes_).astype(np.float32)

    def decision(self, text):
        base = self.baseline.predict_proba([text])[0]
        winner = base.argmax()
        # Short requests and model-detected emergencies retain the existing path.
        if len(text.split()) < 12 or self.classes_[winner] == "Critical":
            return base, False, float(base[winner])
        scores = (self.vectorizer.transform([text]) @ self.index).toarray()[0]
        # Keep the original index order for ties without sorting the full index.
        k = min(3, len(scores))
        cutoff = np.partition(scores, -k)[-k]
        above = np.flatnonzero(scores > cutoff)
        top = np.concatenate((above, np.flatnonzero(scores == cutoff)[:k - len(above)]))
        top = top[np.argsort(-scores[top], kind="stable")]
        similarity = float(scores[top[0]])
        if similarity < .35:
            return base, False, float(base[winner])
        votes = np.average(self.votes[top], weights=scores[top] ** 5, axis=0)
        weight = min(.8, similarity + .12)
        combined = base * (1 - weight) + votes * weight
        # A strong neighbor vote must never inflate the automatic reply gate.
        confidence = min(float(base[combined.argmax()]), float(combined.max()))
        return combined, True, confidence

    def predict_proba(self, texts):
        return np.array([self.decision(text)[0] for text in texts])

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]


class ExpandedPriority(NeighborPriority):
    """Consult the larger index for lower priorities, keeping the original model for escalation."""

    fallback_only = False

    def decision(self, text):
        original, matched, confidence = self.baseline.decision(text)
        if matched and self.fallback_only:
            return original, matched, confidence
        winner = original.argmax()
        if self.classes_[winner] in ("High", "Critical") or len(text.split()) < 12:
            return original, matched, confidence
        scores = (self.vectorizer.transform([text]) @ self.index).toarray()[0]
        top = np.argsort(-scores, kind="stable")[:3]
        if scores[top[0]] < .45:
            return original, matched, confidence
        votes = np.average(self.votes[top], weights=scores[top] ** 5, axis=0)
        choice = votes.argmax()
        if choice == winner:
            return original, matched, confidence
        return votes, True, min(confidence, float(original[choice]))
