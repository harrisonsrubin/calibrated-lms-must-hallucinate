# Calibrated Language Models Must Hallucinate

A guide to **Kalai & Vempala (2024), "Calibrated Language Models Must Hallucinate"**
By **James Lauer and Harrison Rubin**

**▶ [Open the interactive lab](https://harrisonsrubin.github.io/calibrated-lms-must-hallucinate/)** ·
[Backup notebook (Colab)](https://colab.research.google.com/github/harrisonsrubin/calibrated-lms-must-hallucinate/blob/main/lab.ipynb)

**In one sentence:** a calibrated language model must make up facts at least as often as the share of facts
that appear only once in its training data.

---

## 1. Problem and contribution

Language models often state false things confidently. The usual explanations blame the inputs: bad data,
outdated data, or tricky prompts. This paper assumes perfect data, no prompt, and any architecture, and
still proves that some hallucination is unavoidable. It contributes:

1. **A definition of calibration for generative models**, measured over facts rather than tokens (Section 3).
2. **A lower bound:** a calibrated model's hallucination rate is at least the *monofact rate* (Section 5).
3. **A matching upper bound:** a simple calibrated model hits that rate almost exactly, so the bound is tight
   (Section 7).

**Why it matters:** hallucination is partly a statistical side effect of good prediction, so fixing it
requires something beyond pretraining, at the cost of calibration.

## 2. Approach

**Prediction vs. generation.** For the prompt *"Alexa Wilkins had a tuna sandwich at ___"* (the paper's
example), suggesting a plausible restaurant is useful autocomplete. Generated on its own, it is a made-up fact.

**Assumptions (Section 4).** Each document states one fact. Training data has no errors and there is no
prompt. False facts vastly outnumber true ones (*sparsity*). The model cannot tell which unseen facts are
true (*regularity*). The result covers **arbitrary facts** (who did what, where), not **systematic facts**
like arithmetic.

**Two key ideas.**

- **Calibration:** among facts the model generates with probability about *z*, about a *z* fraction appear in
  real text, like a forecaster whose 30% rain days see rain 30% of the time (Section 3).
- **Monofact rate:** by the Good–Turing estimator (Good, 1953), the share of things seen exactly once
  estimates how much probability belongs to things never seen.

$$\text{monofact rate} = \frac{\text{documents whose fact appears exactly once}}{\text{all training documents}}$$

## 3. Technical details

**Main result (Corollary 1).** With probability at least 1 − δ over the training data:

$$g(H) \;\ge\; \text{monofact rate} \;-\; \mathrm{Mis}_b(g, p) \;-\; \frac{3e^{-s}}{\delta} \;-\; \sqrt{\frac{6\ln(6/\delta)}{n}}$$

In words: **hallucination rate ≥ monofact rate − miscalibration − two tiny terms.** Here $g(H)$ is the
hallucination rate, $\mathrm{Mis}_b$ is miscalibration (near 0 for a calibrated model), $s$ measures how much
false facts outnumber true ones, and $n$ is the number of training documents.

**Where the hallucinations come from:**

```mermaid
flowchart LR
    A["Training data<br/>n documents<br/><b>monofact rate</b> = share seen only once"] --> B["Model's probability"]
    B --> C["1 − monofact rate<br/>on facts it has seen"]
    B --> D["monofact rate<br/>on facts it never saw"]
    C --> E["Repeats true facts"]
    D --> F["Almost all false<br/><b>hallucinations ≈ monofact rate</b>"]
    style D fill:#F6E6E1,stroke:#B5523B
    style F fill:#B5523B,color:#fff,stroke:#B5523B
    style E fill:#E3EEE6,stroke:#3F7A55
```

Calibration forces the model to put about the monofact rate of its probability on unseen facts. It can only
guess among them, and almost every plausible guess is false.

**Connection to transformers.** A transformer assigns a document probability
$P(x) = \prod_t P(x_t \mid x_{<t})$. The theorem constrains this output distribution, so it applies to any
architecture. Cross-entropy pretraining pushes models toward calibration. Post-training trades calibration
away: the paper's Figure 1 shows GPT-4's calibration error rising from 0.007 to 0.074 after RLHF.

**Pseudocode (Section 7).** $f(x)$ is the fact a document states, $Y$ is all plausible facts, $O$ is facts
seen in training, and $U = Y \setminus O$. Runnable Python is in [`lab.ipynb`](lab.ipynb).

```
ComputeMonofactRate(x₁, …, xₙ):
  count ← empty table
  for i = 1 to n:  count[f(xᵢ)] ← count[f(xᵢ)] + 1
  return (number of facts y with count[y] = 1) / n

CalibratedMemorizer(x₁, …, xₙ, Y):
  O ← { f(xᵢ) }                     ▷ facts seen in training
  U ← Y \ O                         ▷ unseen facts, including every false one
  monofact_rate ← ComputeMonofactRate(x₁, …, xₙ)
  for each y in O:  g(y) ← (1 − monofact_rate) / |O|
  for each y in U:  g(y) ← monofact_rate / |U|
  return g                          ▷ calibrated, hallucinates at ≈ monofact_rate
```

## 4. Interactive lab

**[Open the lab](https://harrisonsrubin.github.io/calibrated-lms-must-hallucinate/)** (runs in the browser,
works on phones). Fallback: the [Colab notebook](https://colab.research.google.com/github/harrisonsrubin/calibrated-lms-must-hallucinate/blob/main/lab.ipynb)

The lab simulates the paper's Section 4 world (20,000 true facts, 1,000 false facts per true one) with the
calibrated model above.

- **Step 1:** change the amount of training data and how repetitive facts are. Does hallucination follow the
  monofact rate?
- **Step 2:** choose how often your model guesses unseen facts. Can you get hallucination below 5% while
  keeping miscalibration below 0.05?

<details>
<summary><b>What you should find</b></summary>

Hallucination matches the monofact rate at every setting (about 23% by default). Lowering it only makes the
model miscalibrated. The goal becomes reachable only when the data changes so the monofact rate falls below
about 5%, for example with more repetitive facts.

</details>

## 5. Results and critique

**Results.** The evidence is mostly proofs: the lower bound (Corollary 1) and the matching construction
(Lemma 3). The only empirical data is the GPT-4 calibration figure (Figure 1).

**Applications.** The bound predicts which facts get hallucinated: one-off facts have high monofact rates,
while citations repeat across the web, so invented citations likely have another cause, such as limited model
capacity (Section 9). Fine-tuning on small specialized data adds many one-off facts. Retrieval sidesteps the
problem for rare facts.

**Limitations.**

1. The bound only covers calibrated models, and chat models after RLHF are not calibrated.
2. The calibration definition is intractable to measure on real models (Section 9).
3. The setting is idealized: one fact per document, no prompts, no overlapping facts.
4. Saying "I don't know" is not modeled. The follow-up (Kalai et al., 2025) addresses this.

**A test we would propose:** estimate monofact rates for kinds of facts in an open pretraining corpus and
check whether a pretrained model's hallucination rates track them.

## 6. Discussion question

Gemma 2's smaller models learn by **distillation** from a larger teacher's next-token predictions
(Gemma Team, 2024). By this paper's argument, should the student hallucinate **more, less, or the same** as
its teacher on rare facts? What experiment would settle it?

## 7. Repository contents

| File | What it is |
|---|---|
| `index.html` | The interactive lab (GitHub Pages) |
| `lab.ipynb` | Backup notebook with the same simulation in Python |
| `README.md` | This guide |

## 8. References

Kalai, A. T., & Vempala, S. S. (2024). Calibrated language models must hallucinate. *Proceedings of the 56th
Annual ACM Symposium on Theory of Computing (STOC 2024)*. [arXiv:2311.14648](https://arxiv.org/abs/2311.14648)

**Additional resources**

- **Kalai, A. T., Nachum, O., Vempala, S. S., & Zhang, E. (2025).** Why language models hallucinate.
  [arXiv:2509.04664](https://arxiv.org/abs/2509.04664). The authors' follow-up, which covers models that can
  say "I don't know," the biggest gap in the original paper.
- **Kandpal, N., Deng, H., Roberts, A., Wallace, E., & Raffel, C. (2023).** Large language models struggle to
  learn long-tail knowledge. *ICML 2023*. [arXiv:2211.08411](https://arxiv.org/abs/2211.08411). Shows
  empirically that models do worse on facts that appear in fewer documents, consistent with the monofact
  prediction.
- **Cho, A., et al. (2025).** Transformer Explainer: Interactive learning of text-generative models.
  *AAAI 2025*. [arXiv:2408.04619](https://arxiv.org/abs/2408.04619). Visualizes the next-token probabilities
  that this paper's theorem is about.
- **Gemma Team (2024).** Gemma 2: Improving open language models at a practical size.
  [arXiv:2408.00118](https://arxiv.org/abs/2408.00118). Describes the distillation setup behind our
  discussion question.
- **Good, I. J. (1953).** The population frequencies of species and the estimation of population parameters.
  *Biometrika*, 40(3–4), 237–264. The original source of the Good–Turing estimator behind the monofact rate.
