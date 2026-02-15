# MultiPRIDE 2026

**Identity, Toxicity, or Complexity? A Language-Specific Feature Selection Approach to Reclamatory Intent Detection**

Houman Rajabi · Fatemeh Ghavidel · Kourosh Ghahremani

Paper submitted to [EVALITA 2026](https://www.evalita.it/campaigns/evalita-2026/) (Task A: MultiPRIDE), Bari, Italy.

---

## The Problem

Standard hate speech classifiers treat slurs as universally toxic. They aren't. Terms like *queer* or *faggot* carry opposite meanings depending on who's speaking and why. When a content moderation model flags "I am a proud faggot" as hate speech, it silences the exact community it claims to protect. This is the **reclamation paradox**: the word is toxic, but the intent is empowering.

Multilingual transformers (XLM-RoBERTa, mBERT) don't solve this. They assume reclamation looks the same across languages. It doesn't.

## Core Claim

Reclamation is culturally performed, not linguistically universal. Each language leaves different fingerprints:

- **Italian** — Reclamation shows up as long, structured, argumentative text. Users write manifestos defending their identity. Detectable through syntactic complexity (`text_length` as the #1 feature).
- **Spanish** — Reclamation is cushioned by community metadata (hashtags, LGBTQ+ terms) that offset the toxicity of the slur itself. Driven by `hate_speech_score` inversion.
- **English** — Reclamation hinges on implicit irony and in-group signaling that surface features can't capture. The model's best guess—first-person pronouns—fails catastrophically because victims reporting hate speech use "I" and "me" just as much as reclaimers do.

## Architecture

A **Hybrid Fusion** model with two parallel streams:

**Stream A** — Monolingual BERT encoders (`bert-base-uncased`, `dccuchile/bert-base-spanish-wwm-uncased`, `dbmdz/bert-base-italian-uncased`) produce a 768-dim semantic embedding.

**Stream B** — 61 handcrafted sociolinguistic features (morphosyntactic metrics, sentiment dynamics, identity markers) are extracted via spaCy large pipelines, then projected to 128-dim through an MLP encoder.

Both streams are concatenated into a 896-dim joint vector and passed through a **Deep Fusion Block**:

$$h_{fused} = \text{LayerNorm}(\text{ReLU}(W_f \cdot v_{joint}))$$

A Random Forest ranks all 61 features per language independently, selecting the subset that actually matters for that language's reclamation patterns.

### Key Engineered Features

| Feature | Formula | What It Captures |
|---|---|---|
| Paradox Score | $P = S \times (1 - T)$ | Coexistence of positive sentiment and low toxicity |
| Sentiment-Hate Gap | $G = S - T$ | Distance between perceived sentiment and toxicity |
| Reclamatory Intent Score | $I_{rec} = \frac{P \times (1 + R_{self}) \times (1 + E)}{4}$ | Composite indicator weighting identity and empowerment markers |

## Results

| Language | Macro F1 | Reclaimed F1 | Reclaimed Recall | Top Feature |
|---|---|---|---|---|
| Italian | **0.8981** | 0.8333 | 0.7914 | `text_length` |
| Spanish | **0.6960** | 0.4638 | 0.3636 | `hate_speech_score` |
| English | 0.5460 | 0.1463 | 0.1017 | `first_person_ratio` |

### Official Rankings ([MultiPRIDE Leaderboard](https://multipride-evalita.github.io/rankings/))

| Subtask | Rank | F1 | Notes |
|---|---|---|---|
| A1 — Italian | **🥇 1st** out of 24 runs | 0.8981 | Beat MilaNLP (0.8959) and baseline (0.8731) |
| A2 — Spanish | 15th out of 19 runs | 0.6960 | Below baseline (0.7000) |
| A3 — English | 12th out of 18 runs | 0.5460 | Below baseline (0.5760) |

The Italian result is the headline: first place across all teams and runs. The Spanish and English models landed below baseline—that's the honest cost of our approach. Language-specific feature selection pays off when the features actually capture the phenomenon (Italian complexity), and falls short when they don't (English identity markers, Spanish toxicity filtering).

The English model catches only 10% of actual reclamation. It effectively collapses into a majority-class classifier. This isn't just an engineering failure—it reflects a fundamental gap: English reclamation operates through irony, context, and social positioning that no bag of surface features can reach.

## What Went Wrong (Error Analysis)

Four failure modes, each tied to a specific feature mismatch:

- **Agentivity Confusion (EN)**: "Someone called me a faggot... I punched him" triggers reclamation prediction because of first-person pronouns. The user is the *victim*, not the reclaimer. Surface features can't distinguish agents from objects.
- **Toxicity Barrier (EN)**: "Proud faggot reporting in" gets flagged as hate speech. BERT's toxicity weight on "faggot" overrides the explicit positive modifier.
- **Structural Mimicry (IT)**: Formal, well-written reports *about* hate speech match the "manifesto" pattern. The model learned a genre, not an intent.
- **Hierarchy Collapse (ES)**: A sentence-initial slur ("Maricones...") overpowers a trailing pride hashtag. Position matters more than content.

## Limitations

The English dataset has an 8.5% positive class rate (88 out of 1,026 samples). No amount of oversampling fixes a feature set that can't separate the classes. The Italian "Manifesto Theory" may be platform-specific to Twitter/X discourse norms during the collection period.

## What Comes Next

The English ceiling won't break with more features or bigger models. It requires **Semantic Role Labeling** to resolve who-did-what-to-whom, and **contextual metadata** (user bios, social graph) to disambiguate when the text alone is insufficient.

## Citation

```bibtex
@inproceedings{ghavidelrajabi2026multipride,
  title={Ghavidel-Rajabi at MultiPRIDE 2026: Identity, Toxicity, or Complexity? A Language-Specific Feature Selection Approach to Reclamatory Intent Detection},
  author={Rajabi, Houman and Ghavidel, Fatemeh and Ghahremani, Kourosh},
  booktitle={Proceedings of the Ninth Evaluation Campaign of Natural Language Processing and Speech Tools for Italian (EVALITA 2026)},
  year={2026},
  publisher={CEUR-WS.org},
  address={Bari, Italy}
}
```

License: CC BY 4.0 · Contact: rajabi_houman@yahoo.com