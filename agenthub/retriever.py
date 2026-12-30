"""Lightweight TF-IDF / cosine retrieval engine (zero external dependencies)."""

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Dict, List, Tuple

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    title: str
    content: str


DEFAULT_CORPUS: List[DocumentChunk] = [
    DocumentChunk(
        doc_id="policy-refund-01",
        title="Refund & Return Policy",
        content=(
            "Customers can request a full refund within 30 days of delivery for unused items. "
            "Damaged or defective products qualify for priority refund approval. "
            "Refunds above 5000 INR require human finance review before issuing payout."
        ),
    ),
    DocumentChunk(
        doc_id="policy-shipping-02",
        title="Shipping & Delivery SLA",
        content=(
            "Standard shipping takes 3 to 5 business days across major Indian metro cities. "
            "Express shipping delivers within 48 hours. Delayed shipments past 7 days "
            "may be escalated to a support ticket with carrier tracking details."
        ),
    ),
    DocumentChunk(
        doc_id="policy-security-03",
        title="Webhook Security & Verification",
        content=(
            "All outbound review webhooks are signed using HMAC-SHA256 in the X-AgentHub-Signature "
            "header. Receiving services must verify the digest before processing approval or "
            "rejection events to prevent replay or tampering."
        ),
    ),
    DocumentChunk(
        doc_id="policy-account-04",
        title="Account Access & OTP Login",
        content=(
            "Users authenticate using phone OTP or email magic links. Sessions expire after "
            "24 hours of inactivity. Failed login attempts are rate-limited to 5 retries per minute."
        ),
    ),
]


class HybridRetriever:
    """In-memory TF-IDF retriever producing ranked source citations."""

    def __init__(self, documents: List[DocumentChunk] | None = None) -> None:
        self.documents = documents if documents is not None else list(DEFAULT_CORPUS)
        self._doc_tokens: List[List[str]] = [tokenize(f"{d.title} {d.content}") for d in self.documents]
        self._df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            for term in set(tokens):
                self._df[term] += 1
        self._n = len(self.documents)

    def _tfidf_vector(self, tokens: List[str]) -> Dict[str, float]:
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        vec: Dict[str, float] = {}
        for term, count in counts.items():
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((1 + self._n) / (1 + df)) + 1.0
            vec[term] = (count / total) * idf
        return vec

    @staticmethod
    def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(val * b.get(k, 0.0) for k, val in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str, top_k: int = 2) -> List[Tuple[DocumentChunk, float]]:
        q_vec = self._tfidf_vector(tokenize(query))
        scored: List[Tuple[DocumentChunk, float]] = []
        for doc, tokens in zip(self.documents, self._doc_tokens):
            score = self._cosine(q_vec, self._tfidf_vector(tokens))
            if score > 0:
                scored.append((doc, round(score, 4)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
