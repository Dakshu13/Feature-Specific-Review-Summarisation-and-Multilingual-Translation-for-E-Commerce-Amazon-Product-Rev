# Feature-Specific Review Summarisation & Multilingual Translation for E-Commerce

## Why we built it

A single star rating hides what shoppers think, and Tamil and Malayalam readers have few tools for this.


Aspect-based **Tamil and Malayalam** summaries of Amazon subscription-box reviews, built without any gold-standard Tamil/Malayalam references.

MSc Computing (AI & NLP) dissertation, Dublin City University.
Authors: Dakshina Moorthy Ramesh, Aswin Manmathan Sreedharan and Vanisri Kirubakaran(Human evaluation)
Supervisors: Prof. Anya Belz, Dr. Mohammad Saad.

---

## The idea

A single star rating or a single generic summary hides what shoppers actually care about. A review can say *"amazing snacks, but the box arrived damp and the courier left it in the rain."* That is a good product with bad delivery, and an overall summary blurs the two.

**Aspect-based summarisation (ABS)** produces a separate summary per feature of the product or service. This project does it for seven aspects:

`Overall` · `Quality` · `Value for money` · `Packaging` · `Delivery` · `Variety` · `Service`

It then delivers those summaries in **Tamil and Malayalam**, which are low-resource languages with no parallel review corpora and no reference summaries. That makes both generation and evaluation hard.

## Research questions

1. Does filtering out low-helpfulness reviews before summarisation improve aspect-based summary quality?
2. Which method is best for Tamil/Malayalam aspect summaries: one-shot LLM prompting, TF-IDF retrieval (baseline and LLM), or MuRIL retrieval?
3. Which approach best supports generation in low-resource Indian languages, and why is translation needed at all?

## Data

| | |
|---|---|
| Source | Amazon Reviews 2023, Subscription Boxes (reviews merged with product metadata) |
| Filter | Helpful votes > 2 |
| Size | 7,340 rows × 21 columns, 431 unique products |

## Pipelines compared

Four pipeline families, each run with two LLM backends where an LLM is involved (GLM-5.2 and MiniMax-M3), giving seven configurations.

```mermaid
flowchart LR
    A[Filtered English reviews<br/>grouped by product + aspect] --> B[Baseline<br/>TF-IDF extractive draft, translated]
    A --> C[One-Shot LLM<br/>direct Tamil/Malayalam generation]
    A --> D[TF-IDF retrieval + LLM]
    A --> E[MuRIL dense retrieval + LLM]
    B --> F[Tamil / Malayalam summaries]
    C --> F
    D --> F
    E --> F
    F --> G[Automatic evaluation<br/>back-translation to English]
    F --> H[Human evaluation<br/>native speakers]
```

| Pipeline | How it works |
|---|---|
| **Baseline** | TF-IDF extractive English summary, then machine-translated into Tamil/Malayalam |
| **One-Shot LLM** | LLM generates the Tamil/Malayalam summary directly from the reviews (GLM or MiniMax) |
| **TF-IDF + LLM** | TF-IDF retrieves the most relevant reviews, then the LLM summarises them (GLM or MiniMax) |
| **MuRIL + LLM** | MuRIL embeddings retrieve semantically relevant reviews, then the LLM summarises them (GLM or MiniMax) |

[MuRIL](https://huggingface.co/google/muril-large-cased) is a 24-layer BERT Large model pre-trained on 17 Indian languages and their transliterated forms.

## Evaluation

There are no Tamil/Malayalam gold summaries, so the project uses two complementary lenses.

**Automatic (back-translation).** Each Tamil/Malayalam summary is translated back to English with Google Translate and compared against the English reference summary using ROUGE, chrF, SacreBLEU, METEOR and BERTScore.

**Human (native speakers).** One Tamil and one Malayalam annotator scored 11 sampled products per pathway × 7 aspects, on a 1–5 Likert scale for **Fluency**, **Adequacy** and **Usefulness**. Annotators saw only the target-language summary plus the product title and aspect, which mirrors what an end user would see.

## Key findings

**1. Automatic metrics and human judgement disagree completely.**

| | Baseline | MuRIL + GLM |
|---|---|---|
| ROUGE-L (back-translated) | **0.745** | 0.018 to 0.07 (LLM pathways) |
| Human score, Tamil (1–5) | 2.40 (lowest) | **4.45** (highest) |
| Human score, Malayalam (1–5) | 2.31 (lowest) | **4.48** (highest) |

The baseline wins on lexical overlap because it translates a fixed English extractive draft, so its back-translation overlaps with itself almost perfectly. The LLM pipelines paraphrase, which lowers n-gram overlap without lowering quality. ROUGE-L swings roughly 42× across pipelines while BERTScore F1 barely moves.

**2. Retrieval-augmented generation wins on what users actually perceive.**
MuRIL + GLM ranked first on every human dimension in both languages.

**3. The differences are statistically significant.**
- Friedman omnibus test: significant for Fluency, Adequacy, Usefulness and Average in both languages (p ≤ 0.0001).
- Pairwise Wilcoxon: MuRIL + GLM significantly beats the Baseline, One-Shot GLM, One-Shot MiniMax and TF-IDF + MiniMax in both languages (p ≤ 0.05).
- No significant difference between MuRIL + GLM and TF-IDF + GLM, or between MuRIL + GLM and MuRIL + MiniMax.
- GLM outperformed MiniMax as a generation backend across the pipelines.

## Limitations

- **No gold references.** Back-translation is an indirect proxy for quality.
- **Unequal pathway coverage.** Free-tier NVIDIA/Colab rate limits (HTTP 429 for GLM, HTTP 400 for MiniMax) capped the MuRIL runs at 76 and 52 products out of roughly 430. This is an infrastructure gap, not a model failure.
- **Metrics miss sentiment fidelity.** ROUGE, chrF and BERTScore cannot detect a sentiment flip (for example, positive packaging feedback turned negative).
- **Small human-evaluation panel.** Two annotators and 11 products per pathway is enough for significance testing, but a larger panel would generalise better.

## Future work

- Re-run the MuRIL pathway on stable, non-free-tier infrastructure to close the coverage gap.
- Run a controlled, equal-sample re-evaluation across all pathways.
- Scale human evaluation to the full product set.

## Tech stack

Python · TF-IDF · MuRIL · GLM-5.2 · MiniMax-M3 · Google Translate · ROUGE · chrF · SacreBLEU · METEOR · BERTScore · Friedman and Wilcoxon tests
