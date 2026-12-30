---
license: apache-2.0
language:
- en
pipeline_tag: text-classification
tags:
- multi-label-classification
- topic-classification
- ai-news
- arxiv
- embeddinggemma
---

# Fiszka 0.6: a small network that reads AI news and papers

Give Fiszka an AI paper abstract or a news article and it returns three things:

- **topics**: one to three out of 17 (language models, agents, security, robotics, business and more),
- **section**: technology, business, policy or ecosystem,
- **type**: news, release, analysis, tutorial, opinion, paper or incident.

It is one 401,396-weight network on top of EmbeddingGemma 2 embeddings. It runs on a CPU with numpy; computing the embedding is the slow part.

![Fiszka 0.3 on the lab's page: a news post passes through the layers and lands on its topics](fiszka.jpg)

Built by [Creative AI Driven PM](https://creativeaidrivenpm.com/) in [aipoc-lab](https://aipoclab.creativeaidrivenpm.com/en),
a one-person AI lab. I learn, build and test what actually works.
Fiszka has tagged new texts in the lab since 7 November 2026, version 0.6 since 23 December 2026.
Live demo of 0.6 in your browser: [aipoclab.creativeaidrivenpm.com/en/fiszka](https://aipoclab.creativeaidrivenpm.com/en/fiszka).

## Quick start

```bash
ollama pull embeddinggemma-2:270m
pip install numpy
python fiszka.py --title "ReAct agents for web browsing" --text "We present an agent that plans multi-step actions ..."
```

The text needs at least 200 characters. Output is one JSON line per text: topics, section, type and all probabilities.
For many texts, send JSON lines `{"title": ..., "text": ...}` on stdin.
Already have 768-d EmbeddingGemma 2 vectors? Add `--vectors file.npy`, one row per text. Ollama is then not needed.

## What changed since 0.3

| | 0.3 | 0.6 |
|---|---|---|
| Output | topics | topics, section, type |
| Reads | the embedding | the embedding and 5,000 words and word pairs |
| Weights | 252,194 | 401,396 |
| No topic over the threshold | empty list | the single most confident topic |
| Topic F1, hand-labelled set 1 (75 texts) | 0.510 | **0.542** |
| Topic F1, hand-labelled set 2 (83 texts) | 0.554 | **0.640** |

**Read the F1 gain with care:** I refined the topic definitions after looking at these same 158 texts, so it may be overstated.
In a blind test on 80 texts where the two versions disagreed, I picked 0.6 38 times, 0.3 26 times, and 16 were ties. That points the same way, but it is not proof.

Version 0.3 is still here, complete, in [`v0.3/`](v0.3/README.md): weights, code, training script and its model card.

## Section and type

Measured on the newest news and blog posts, only where two teacher models agreed. This is agreement with models, not with a person,
and the same models labelled the training data.

| | Texts | Agreement | Weak spots |
|---|---:|---:|---|
| Section | 140 | 91.4% | ecosystem (one example in the test) |
| Type | 129 | 76.0% | paper outside arXiv 1 of 5, release 39 of 51, almost no incidents or tutorials to test on |

## How it works

1. The arXiv header and HTML are stripped, then the input is `title: {title} | text: {first 4,000 characters}`.
2. EmbeddingGemma 2 (`embeddinggemma-2:270m` in Ollama) turns the text into 768 numbers.
3. Three hidden layers (256, 128, 64, ReLU), a direct path from the embedding, and TF-IDF votes from 5,000 known words all add up to 28 outputs.
4. 17 topics (independent, threshold 0.517, at most three), 4 sections and 7 types (one of each).

## Training

About 27,000 texts the lab collected between August and December 2026, mostly arXiv abstracts. Labels come from open-weight models only:
DeepSeek V4.1 Flash 1017, Qwen4 35B and NVIDIA Nemotron 3.5 Lightning. My hand-labelled texts were used for testing, never for training.
The 0.6 training set is not public yet. The [public dataset](https://huggingface.co/datasets/aipoc-lab/fiszka-dataset) and `v0.3/train.py` reproduce version 0.3.

## Limitations

- One person labelled the topic test sets, and they are small: differences below about 0.03 F1 are noise.
- Trained on English texts about AI. Other languages and domains are untested.
- The vectors must come from `embeddinggemma-2:270m` with exactly the input format above.
- Meant for tagging and browsing content, not for decisions about people.

## Links

- [Project page](https://ch3sh1r3xx11.github.io/fiszka/) with version 0.3 running in your browser
- [Version 0.3 on Instagram](https://github.com/ch3sh1r3xx11/fiszka-dekoder-instagram): the whole model in six images, and the decoder

Apache 2.0. EmbeddingGemma 2 is a separate model with its own license and is not included here.
