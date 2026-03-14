# LLM Data Quality Filtering — A Small Experiment

A hands-on notebook exploring two simple approaches to filtering high-quality text for LLM pre-training: a **fastText classifier** and **perplexity scoring**. Both methods are compared on the same examples to see where they agree and where they don't.

---

## What this is about

Not all text on the web is worth training a language model on. A raw crawl gives you Wikipedia articles mixed in with spam, SEO junk, forum noise, and broken pages. This notebook is a small experiment to see how well two classic filtering techniques can separate the good from the bad.

---

## Approaches

**1. fastText Classifier**
Train a binary text classifier using Wikipedia as positive examples (high quality) and C4 documents as negative examples. The model learns stylistic and vocabulary patterns that distinguish encyclopedic writing from general web text.

**2. Perplexity Scoring**
Train a trigram language model on Wikipedia, then score new text by how "surprised" the model is. Low perplexity means the text looks familiar and well-formed. High perplexity usually means noise, garbled text, or very unusual writing.

---

## Notebook Structure

| Section | Description |
|---|---|
| Setup | Install and import dependencies |
| Load Data | Stream Wikipedia and C4 samples from HuggingFace |
| Prepare Dataset | Format data into fastText training format |
| Train Classifier | Train and evaluate the fastText model |
| Perplexity Scoring | Build an n-gram LM and compute perplexity scores |
| Comparison | Run both methods side by side, look for disagreements |
| Conclusion | Reflection on when each approach fits |

---

## Dependencies

```bash
pip install fasttext datasets nltk
```

No compilation required — the notebook uses a pure Python trigram model instead of KenLM, so setup is straightforward.

---

## Data

- **Wikipedia** (`wikipedia`, `20220301.en`) — used as the high-quality reference
- **C4** (`c4`, `en`) — used as the lower-quality baseline

Both are loaded via HuggingFace streaming, so only a small sample is downloaded (~2000 documents each). First run will take a few minutes.

---

## Quick Notes

- The fastText model trains in seconds on CPU
- The n-gram LM takes under a minute to build
- Perplexity threshold is set to `5000` by default — worth tuning based on your score distributions
- The classifier reflects "similarity to Wikipedia style", not quality in an absolute sense

---

## Key Takeaway

The two methods capture different things. The classifier is better at catching stylistic mismatch; perplexity is better at catching incoherent or garbled text. Neither is perfect alone — combining them is how real pipelines (like MassiveText or C4 itself) get cleaner training data.
