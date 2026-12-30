"""Fiszka 0.6: topics, section and type for AI news and papers (401,396 weights, one network).

Standalone inference: numpy + Python standard library. Embeddings come from a local Ollama server
running EmbeddingGemma 2 (`ollama pull embeddinggemma-2:270m`).

    python fiszka.py --title "Some paper title" --text "Abstract or article body ..."
    echo '{"title": "...", "text": "..."}' | python fiszka.py          # one JSON object per line
    python fiszka.py --vectors vectors.npy < texts.jsonl                # your own 768-d embeddings, one row per text

Set OLLAMA_HOST if Ollama is not on http://localhost:11434.
"""
import argparse
import html
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# Text preparation: must match training exactly, otherwise the embeddings drift.
ARXIV_HEADER = re.compile(r"^\s*arXiv:\S+\s+Announce Type:\s*\S+\s*(Abstract:)?\s*")
HTML_TAG = re.compile(
    r"</?(?:a|abbr|article|aside|blockquote|br|button|code|dd|div|dl|dt|em|figcaption|figure|footer|form|h[1-6]|header|hr|"
    r"iframe|img|input|li|link|main|meta|nav|ol|p|picture|pre|section|source|span|strong|sub|sup|svg|table|tbody|td|th|"
    r"thead|time|tr|ul|video)(?:\s[^>]*)?/?>|</?[biu]>", re.IGNORECASE)
WORD = re.compile(r"(?u)\b\w\w+\b")
NO_TEXT_BLOCK = re.compile(r"<(script|style|svg)\b.*?</\1>", re.IGNORECASE | re.DOTALL)


def clean(text):
    """Strip the arXiv announcement header and HTML markup; plain text passes through unchanged."""
    text = ARXIV_HEADER.sub("", text or "")
    if not HTML_TAG.search(text):
        return text
    text = html.unescape(HTML_TAG.sub(" ", NO_TEXT_BLOCK.sub(" ", text)))
    return re.sub(r"\s*\n\s*", "\n", re.sub(r"[^\S\n]+", " ", text)).strip()


def softmax(L, divide=1):
    e = np.exp(L - L.max(1, keepdims=True)) / divide
    return e / e.sum(1, keepdims=True)


def document(title, text, limit):
    """EmbeddingGemma document format used in training."""
    return f"title: {(title or '').strip() or 'none'} | text: {clean(text)[:limit]}"


def load_safetensors(path):
    """Minimal reader for float32 safetensors files (no extra dependency)."""
    raw = Path(path).read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    body = raw[8 + n:]
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "F32":
            raise ValueError(f"{name}: expected F32, got {info['dtype']}")
        start, end = info["data_offsets"]
        tensors[name] = np.frombuffer(body[start:end], dtype="<f4").reshape(info["shape"])
    return tensors


class Fiszka:
    def __init__(self, folder=HERE):
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        t = load_safetensors(folder / "model.safetensors")
        # weights are stored like torch.nn.Linear: (out_features, in_features)
        self.hidden = [(t[f"hidden.{i}.weight"].T, t[f"hidden.{i}.bias"]) for i in range(len(self.config["hidden_layers"]))]
        self.output = (t["output.weight"].T, t["output.bias"])
        self.skip = (t["skip.weight"].T, t["skip.bias"])
        self.words = (t["words.weight"].T, t["words.bias"])
        self.idf = t["words.idf"]
        self.vocabulary = {w: i for i, w in enumerate((folder / "words.txt").read_text(encoding="utf-8").split("\n"))}
        self.section_weights = np.array(self.config["section_weights"])
        self.topics, self.sections, self.types = ([x["key"] for x in self.config[k]] for k in ("topics", "sections", "types"))

    def word_vector(self, text):
        """TF-IDF over the 5,000 known words and word pairs: (indices, L2-normalised values)."""
        tokens = WORD.findall(text.lower())
        counts = {}
        for w in tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]:
            i = self.vocabulary.get(w)
            if i is not None:
                counts[i] = counts.get(i, 0) + 1
        idx = np.fromiter(counts, dtype=int, count=len(counts))
        v = (1 + np.log(np.fromiter(counts.values(), dtype=float, count=len(counts)))) * self.idf[idx]
        return idx, v / (np.linalg.norm(v) or 1)

    def probabilities(self, vectors, texts):
        """vectors: (n, 768) EmbeddingGemma 2 embeddings, texts: the same n {"title", "text"} -> topics (n, 17), sections (n, 4), types (n, 7)."""
        h = x = np.asarray(vectors, dtype=np.float32)
        if x.shape != (len(texts), self.config["embedding"]["dim"]):
            raise ValueError(f"expected {len(texts)} vectors of {self.config['embedding']['dim']} numbers, got {x.shape}")
        for W, b in self.hidden:
            h = np.maximum(0, h @ W + b)
        L = (h @ self.output[0] + self.output[1] + x @ self.skip[0] + self.skip[1] + self.words[1]).astype(float)
        for n, t in enumerate(texts):
            idx, v = self.word_vector(f"{t.get('title') or ''}\n\n{clean(t.get('text'))[:self.config['embedding']['char_limit']]}")
            L[n] += v @ self.words[0][idx]
        a, b = len(self.topics), len(self.topics) + len(self.sections)
        # sections were trained with class weights; dividing by them restores the real frequencies
        return 1 / (1 + np.exp(-L[:, :a])), softmax(L[:, a:b], self.section_weights), softmax(L[:, b:])

    def decide(self, p):
        """Up to max_topics topics over the threshold; if none passes, the single most confident one."""
        order = np.argsort(-p, kind="stable")
        return [self.topics[i] for i in order[:self.config["max_topics"]] if p[i] >= self.config["threshold"]] or [self.topics[order[0]]]

    def embed(self, texts, batch=16):
        """texts: list of {"title", "text"} -> (n, 768) embeddings from Ollama."""
        emb = self.config["embedding"]
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        host = host if host.startswith("http") else f"http://{host}"
        inputs = [document(t.get("title"), t.get("text"), emb["char_limit"]) for t in texts]
        out = []
        for i in range(0, len(inputs), batch):
            body = json.dumps({"model": emb["ollama_model"], "input": inputs[i:i + batch], "truncate": True}).encode()
            req = urllib.request.Request(f"{host}/api/embed", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                vecs = json.load(r)["embeddings"]
            if len(vecs) != len(inputs[i:i + batch]) or any(len(v) != emb["dim"] for v in vecs):
                raise RuntimeError("Ollama returned a wrong number of embeddings or a wrong dimension")
            out += vecs
        return np.asarray(out, dtype=np.float32)

    def tag(self, texts, vectors=None):
        """texts: list of {"title", "text"} -> list of results; "topics" is None for too short texts."""
        results = [{"topics": None, "reason": f"text shorter than {self.config['min_chars']} characters"} for _ in texts]
        keep = [i for i, t in enumerate(texts) if len(clean(t.get("text"))) >= self.config["min_chars"]]
        if keep:
            chosen = [texts[i] for i in keep]
            X = self.embed(chosen) if vectors is None else np.asarray(vectors)[keep]
            for i, p, s, t in zip(keep, *self.probabilities(X, chosen)):
                results[i] = {"topics": self.decide(p), "section": self.sections[int(s.argmax())], "type": self.types[int(t.argmax())],
                              "probabilities": {k: round(float(v), 4) for k, v in zip(self.topics, p)},
                              "section_probabilities": {k: round(float(v), 4) for k, v in zip(self.sections, s)},
                              "type_probabilities": {k: round(float(v), 4) for k, v in zip(self.types, t)}}
        return results


def main():
    p = argparse.ArgumentParser(description="Fiszka: topics, section and type of AI texts")
    p.add_argument("--title")
    p.add_argument("--text")
    p.add_argument("--vectors", type=Path, help=".npy file with precomputed (n, 768) EmbeddingGemma 2 embeddings")
    p.add_argument("--model", type=Path, default=HERE, help="folder with config.json and model.safetensors")
    a = p.parse_args()
    f = Fiszka(a.model)
    if a.text is not None:
        texts = [{"title": a.title, "text": a.text}]
    else:
        texts = [json.loads(line) for line in sys.stdin if line.strip()]
    for t, r in zip(texts, f.tag(texts, np.load(a.vectors) if a.vectors else None)):
        print(json.dumps({"title": t.get("title"), **r}, ensure_ascii=False))


if __name__ == "__main__":
    main()
