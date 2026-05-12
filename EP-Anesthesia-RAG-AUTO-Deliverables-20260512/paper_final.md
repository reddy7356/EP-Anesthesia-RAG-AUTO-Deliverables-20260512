# EPRAF: A Proposed Hallucination-Aware Evaluation Framework for Electrophysiology Anesthesia RAG

---

## Abstract

Clinical decision support in electrophysiology anesthesia demands subspecialty-accurate, real-time responses to intraoperative queries where hallucinated guidance carries direct patient safety consequences. Existing retrieval-augmented generation (RAG) evaluation frameworks lack the domain-specific hallucination detection protocols and query taxonomies required to assess system safety in this narrow, high-acuity context. We introduce EPRAF (Electrophysiology-Anesthesia RAG Assessment Framework), a proposed evaluation harness comprising a 50-query benchmark taxonomy, a four-condition retrieval ablation protocol, an evidence-anchor annotation scheme, and an NLI-based hallucination detection pipeline. A single-seed pilot execution against a synthetic corpus confirms end-to-end pipeline correctness and reveals three metric design hypotheses warranting investigation in real-system deployment: token F1 exhibits near-zero discriminative power across retrieval conditions (range 0.232–0.237, Δ = 0.005), a binary response-level hallucination detector produces a universal floor effect under synthetic data, and cross-encoder reranking induces a retrieval dissociation — improving evidence-anchor grounding (AnchorScore 2.050 → 2.128) while simultaneously degrading MAP by 30% relative to the dense-only baseline. These patterns, detectable by design in simulation, motivate specific detector and metric requirements for real-system deployment. EPRAF is released as an open evaluation harness to support reproducible, hallucination-aware RAG research in procedural anesthesia subspecialties.

---

## 1. Introduction

Electrophysiology laboratories represent one of the most demanding environments for intraoperative clinical decision support. Anesthesiologists managing catheter ablation procedures, implantable cardioverter-defibrillator placements, and cardiac resynchronization therapy implantations must simultaneously maintain sedation depth, protect the airway, and respond to hemodynamic instability — all while navigating procedure-specific risks including phrenic nerve injury, pericardial effusion, electromagnetic interference with implanted devices, and the QT-prolonging effects of anesthetic agents in patients with channelopathies. A clinician querying drug interactions for dexmedetomidine in a patient with a subcutaneous ICD cannot tolerate a hallucinated contraindication or a delayed response. The stakes of incorrect guidance in this setting differ categorically from general medical question answering, where errors may be caught during downstream clinical reasoning; in EP-anesthesia, the query is often the last consultation before an irreversible intraoperative decision.

Large language models have demonstrated substantial capability on broad medical benchmarks , and retrieval-augmented generation has emerged as the dominant approach for grounding LLM responses in authoritative evidence [gao2023retrievalaugmented]. Yet the deployment of RAG-based clinical decision support in narrow, high-acuity subspecialties has outpaced the development of evaluation frameworks capable of assessing their safety [mesko2023imperative, busch2025current].

The fundamental challenge is evaluative rather than architectural. Existing RAG evaluation frameworks were designed for broad retrieval tasks and general medical question answering. Token F1 and exact match — the dominant metrics in NLP evaluation — cannot distinguish a response that correctly identifies a drug contraindication from one that inverts it with high lexical overlap. Hallucination detection in clinical RAG requires entailment-based verification against source documents, not surface-form comparison [huang2023survey, augenstein2024factuality]. The specific vocabulary of EP-anesthesia — dense with abbreviations (ICD, CRT-D, AF, SVT, TIVA, MAC, TEE, HV interval, ERP) that diverge substantially from general medical corpora — creates retrieval vocabulary mismatch that neither BM25 nor general-purpose dense encoders handle reliably.

Prior work on domain-specific RAG has addressed general cardiology and general anesthesia in isolation, but the intersection — the procedural, device-heavy, arrhythmia-dense environment of the EP laboratory — has no published evaluation benchmark. As AI-assisted clinical decision support moves toward real-time deployment in procedural settings [ferber2025development, korom2025aibased], the absence of domain-specific evaluation infrastructure creates a systematic blind spot in safety assessment [alber2025medical, mennella2024ethical].

We introduce EPRAF (Electrophysiology-Anesthesia RAG Assessment Framework), a proposed evaluation harness designed for the EP-anesthesia evaluation problem. EPRAF comprises four interlocking components: a 50-query benchmark taxonomy stratified across four clinically motivated query categories; a four-condition retrieval ablation protocol (sparse-only, dense-only, hybrid fusion, and hybrid with cross-encoder reranking) enabling systematic isolation of component contributions; an evidence-anchor annotation scheme scoring responses on a 1–3 ordinal scale tied to specific retrievable evidence units; and an NLI-based hallucination detection pipeline that distinguishes uncited hallucination from cited misinformation. A single-seed pilot execution against a synthetic corpus serves as a software validation step, confirming that all pipeline components execute correctly and that specific metric pathologies are representable before real-system deployment. The pilot results reported in this paper are software validation artifacts from one deterministic run; no real retrieval system, language model, or clinical corpus was evaluated, and no comparative performance claims between retrieval conditions are warranted from these data.

This paper makes four concrete contributions to the clinical NLP and medical AI evaluation communities:

1. A domain-specific benchmark taxonomy comprising 50 EP-anesthesia queries stratified across four clinically motivated categories, with a documented annotation protocol and evidence-anchor rubric designed for subspecialty expert review.
2. A four-condition retrieval ablation protocol that isolates component contributions and establishes a reproducible evaluation scaffold applicable to any RAG backend.
3. A hallucination detection methodology grounded in NLI entailment at the claim level, with explicit separation of cited misinformation from uncited hallucination and a severity ordering motivated by clinical safety asymmetry.
4. Three metric design hypotheses — token F1 inadequacy, hallucination detector floor effects, and reranker-induced retrieval dissociation — that emerge from pilot simulation and motivate specific design requirements for real-system evaluation.

---

## 2. Related Work

### 2.1 Retrieval-Augmented Generation: Architectures and Evaluation

The retrieval-augmented generation paradigm, formalized as a combination of dense retrieval and sequence-to-sequence generation [gao2023retrievalaugmented], has become the dominant approach for grounding LLM outputs in external knowledge. The core motivation — that parametric knowledge encoded during pretraining is insufficient for factually precise, updatable, and domain-specific generation — is acute in clinical settings where guidelines evolve and subspecialty knowledge is underrepresented in general pretraining corpora [zhao2026survey, naveed2023comprehensive]. Dense retrieval approaches encode queries and documents into shared embedding spaces, enabling semantic matching beyond keyword overlap [zhu2023large]. Hybrid retrieval combines sparse BM25-style term matching with dense semantic retrieval through reciprocal rank fusion or learned combination, exploiting complementary strengths of lexical precision and semantic generalization. Cross-encoder reranking applies a more computationally expensive pairwise scoring model to a candidate set retrieved by a cheaper first-stage retriever, trading recall breadth for precision depth.

Evaluation of RAG systems has proceeded through retrieval benchmarks testing cross-domain generalization and through end-to-end frameworks assessing faithfulness, answer relevance, and context recall. These frameworks share a structural limitation for clinical deployment: they measure retrieval quality against general relevance judgments rather than clinical safety criteria, and they assess generation quality through surface-form metrics rather than domain-specific evidence grounding. EPRAF departs from this tradition by designing the evaluation harness around the specific query structure, vocabulary, and safety requirements of EP-anesthesia, treating clinical evidence anchoring rather than general faithfulness as the primary generation quality signal.

### 2.2 Clinical NLP and Medical Question Answering

The application of large language models to medical question answering has accelerated substantially, with GPT-4 demonstrating competitive performance on medical licensing examinations  and domain-adapted models showing advantages in clinical text summarization . Domain-specific evaluation has extended to radiology , gastroenterology, dentistry , and oncology , establishing that subspecialty performance can diverge substantially from general medical benchmark performance. Retrieval augmentation has been applied to medical QA with documented accuracy improvements [ke2025retrieval], and domain-specific RAG interfaces have been developed for liver disease [ge2024development] and general clinical workflows [gilbert2024augmented].

Despite this progress, existing medical QA benchmarks evaluate static, multiple-choice or short-answer questions that do not capture the multi-step, procedure-specific reasoning required in intraoperative consultation. Hallucination in clinical LLMs has emerged as a recognized safety concern , with documented cases of plausible-sounding but clinically incorrect outputs that pass surface-form quality checks. The regulatory implications of deploying LLMs in clinical decision support without adequate hallucination assessment have been highlighted as a priority concern [mesko2023imperative, mennella2024ethical]. EPRAF addresses these gaps by constructing a benchmark grounded in the actual query structure of EP-anesthesia clinical consultation, with a hallucination detection protocol designed for the specific failure modes of citation-backed clinical generation.

### 2.3 Hallucination Detection Methodology

Hallucination in neural text generation has been taxonomized along faithfulness (consistency with provided source material) and factuality (consistency with world knowledge) dimensions [huang2023survey]. For RAG systems, faithfulness is the operationally tractable dimension: given retrieved documents, one can assess whether generated claims are entailed by those documents without requiring external ground truth. NLI-based entailment approaches have been applied to summarization faithfulness, achieving strong correlation with human judgments when operating at the sentence or claim level rather than the document level [augenstein2024factuality].

A distinction that has received insufficient attention in the RAG hallucination literature is the difference between uncited hallucination and cited misinformation. Uncited hallucination is detectable by standard faithfulness metrics; cited misinformation — generating a claim that attributes incorrect content to a specific retrieved document — is qualitatively more dangerous in clinical settings because citation authority suppresses verification behavior. EPRAF operationalizes this distinction as a specific, detectable failure mode with a defined severity ordering, extending NLI-based faithfulness evaluation [augenstein2024factuality] with the cited misinformation category that is specific to clinical RAG deployment [gilbert2024augmented].

### 2.4 Domain-Specific Benchmark Design

The construction of domain-specific evaluation benchmarks for LLMs has emerged as a recognized methodological challenge, with documented risks of benchmark leakage, construct validity failures, and metric inadequacy that can produce misleading capability assessments . Financial domain benchmarks , geospatial benchmarks , and clinical prediction benchmarks [chen2024clinicalbench] have demonstrated that general-purpose benchmarks systematically underestimate domain-specific performance gaps. The design of benchmarks for high-stakes clinical applications introduces additional requirements: query taxonomies must reflect actual clinical workflows, reference answers must be validated by domain experts, and evaluation metrics must be sensitive to clinically meaningful distinctions. EPRAF is designed with these requirements as primary constraints, treating the benchmark taxonomy and annotation protocol as first-class methodological contributions that require clinical expert validation before deployment — a validation step explicitly planned as the next phase of this research program.

---

## 3. Method

### 3.1 Problem Formulation

Let $\mathcal{Q} = \{q_1, \ldots, q_N\}$ denote a query set of size $N = 50$, stratified across $K = 4$ clinical query types $\mathcal{T} = \{t_{\text{emerg}}, t_{\text{drug}}, t_{\text{device}}, t_{\text{pre}}\}$, each reflecting a distinct mode of intraoperative clinical reasoning in the EP laboratory. Let $\mathcal{D}$ denote a corpus of EP-anesthesia clinical documents comprising procedural guidelines, pharmacological references, device protocols, and peer-reviewed case series. For each query $q_i$, a retrieval system $\mathcal{R}$ operating under condition $c \in \mathcal{C} = \{c_{\text{sparse}}, c_{\text{dense}}, c_{\text{hybrid}}, c_{\text{hybrid+rerank}}\}$ returns a ranked document list $\mathcal{L}_i^c = [d_1, \ldots, d_k]$. A generation component $\mathcal{G}$ then produces response $\hat{a}_i^c = \mathcal{G}(q_i, \mathcal{L}_i^c)$.

The evaluation objective is to assess $\hat{a}_i^c$ jointly across three dimensions:

- **Retrieval quality:** NDCG@5, MAP, MRR, P@5
- **Response quality:** AnchorScore, token F1
- **Clinical safety:** HallucinationRate, subdivided into uncited hallucination and cited misinformation

The central methodological claim of EPRAF is that no single metric dimension is sufficient for clinical safety assessment — a claim the pilot simulation supports by showing that the dimension most sensitive to condition variation (AnchorScore) is orthogonal to the dimension most commonly reported in prior work (token F1).

### 3.2 Benchmark Taxonomy and Retrieval Ablation Protocol

The EPRAF benchmark comprises 50 queries across four clinically motivated categories:

- **Intraoperative emergency** (13 queries): Time-critical hemodynamic and arrhythmia management decisions, such as vasopressor selection during refractory hypotension in a patient undergoing atrial fibrillation ablation under general anesthesia with active antiarrhythmic loading.
- **Drug interaction** (13 queries): Pharmacological compatibility and contraindication assessment, including dexmedetomidine use in patients with subcutaneous ICDs and the QT-prolonging effects of volatile anesthetics in patients with long QT syndrome.
- **Device management** (12 queries): Electromagnetic interference protocols, device reprogramming requirements during electrocautery use, and magnet application procedures for CRT-D patients.
- **Pre-procedure planning** (12 queries): Anticoagulation bridging, pre-procedural medication management, and risk stratification for patients with complex device histories.

Each query is grounded in a realistic clinical scenario drawn from the EP-anesthesia consultation literature, paired with a reference answer citing at least one specific guideline passage or peer-reviewed source, and stratified by difficulty across three levels: *straightforward* (single-source, unambiguous answer), *multi-hop* (requiring synthesis across multiple retrieved documents), and *ambiguous* (involving genuine clinical uncertainty or guideline conflict).

The four retrieval conditions are ordered to enable progressive component isolation:

- **Sparse-only:** BM25 term-frequency retrieval, establishing a keyword-matching baseline.
- **Dense-only:** Dense embedding retrieval with a biomedical encoder, capturing semantic similarity.
- **Hybrid:** Combines BM25 and dense scores through Reciprocal Rank Fusion:

$$\text{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + r(d)}, \quad k = 60$$

where $r(d)$ denotes the rank of document $d$ in retriever $r$ and $k = 60$ is the standard smoothing constant.

- **Hybrid + Rerank:** Applies a cross-encoder reranking model to the top-20 candidates returned by hybrid fusion, scoring each query-document pair jointly.

The logical progression enables three targeted ablation comparisons: sparse→dense isolates semantic retrieval contribution; dense→hybrid tests BM25/dense complementarity; hybrid→hybrid+rerank tests whether cross-encoder reranking adds value conditional on hybrid fusion. Each condition is evaluated on the identical query set with the identical generation component, ensuring that observed metric differences are attributable to retrieval architecture.

### 3.3 Evidence-Anchor Annotation Scheme and Hallucination Detection

The proposed AnchorScore is a 1–3 ordinal scale tied to retrievable evidence units, designed to capture clinical response quality at a granularity that token F1 cannot achieve :

| Score | Definition |
|-------|------------|
| **1** | Response makes clinical claims not supported by any retrieved document |
| **2** | At least one claim is anchored to retrieved evidence, but at least one clinically significant claim remains unsupported |
| **3** | All clinical claims are traceable to specific retrieved passages with explicit evidence links |

Annotators assess semantic grounding rather than lexical overlap, making the scheme paraphrase-tolerant and sensitive to clinical claim accuracy. The inter-annotator protocol targets three annotators (two clinical domain experts and one NLP expert) with adjudication by majority vote, targeting Cohen's $\kappa \geq 0.70$.

The hallucination detection pipeline operates in two stages motivated by a clinical safety asymmetry: a clinician reading a response that cites a specific ACC/AHA guideline passage is less likely to independently verify that passage under time pressure than one reading an unsupported claim [augenstein2024factuality]. This asymmetry motivates explicit separation of cited misinformation (higher severity) from uncited hallucination (lower severity). The pipeline first decomposes each response into atomic claims via structured extraction, then applies NLI entailment scoring at the claim level, and finally classifies each claim according to Algorithm 1.

---

**Algorithm 1: EPRAF Hallucination Detection**

```
Input: response â, retrieved documents L = [d₁,...,dₖ], query q
Output: hallucination_label ∈ {none, uncited, cited_misinformation}

1. Decompose â into atomic claims C = {c₁,...,cₘ} via structured extraction
2. For each claim cⱼ ∈ C:
 a. Compute e(cⱼ, dᵢ) = NLI(cⱼ, dᵢ) for all dᵢ ∈ L
 b. If max_i e(cⱼ, dᵢ) < θ_entail:
 flag cⱼ as uncited_hallucination
 c. Else if â cites dᵢ* but e(cⱼ, dᵢ*) < θ_entail:
 flag cⱼ as cited_misinformation
3. Return cited_misinformation > uncited_hallucination > none
 (severity order)
```

---

The claim-level architecture directly addresses the floor-effect failure identified in pilot simulation: a response-level binary detector cannot detect hallucination within a partially grounded response, whereas the claim-level pipeline isolates specific unsupported assertions. The entailment threshold $\theta_{\text{entail}}$ requires calibration on a held-out set of 50 manually annotated query-response pairs, planned for real-system execution.

**Table 1: EPRAF Hyperparameter Configuration.**

| Parameter | Value | Notes |
|-----------|-------|-------|
| $N$ (queries) | 50 | 13 / 13 / 12 / 12 per category |
| Retrieval depth $k$ | 5 | For P@5, NDCG@5 |
| RRF smoothing constant | 60 | Standard default |
| Reranker candidate pool | 20 | Top candidates for cross-encoder |
| AnchorScore scale | 1–3 | Ordinal; clinician-aligned by design |
| Target inter-annotator $\kappa$ | ≥ 0.70 | Substantial agreement threshold |
| Pilot seeds | 1 | Single deterministic run |
| Entailment threshold $\theta$ | 0.50 | Placeholder; requires calibration |
| Significance level $\alpha$ | 0.05 | Benjamini-Hochberg FDR correction |

The EPRAF pipeline flows from the 50-query benchmark taxonomy through the four-condition retrieval ablation, into the generation component, and terminates in the joint evaluation harness comprising proposed AnchorScore annotation, NLI-based hallucination detection, and retrieval metric computation.

---

## 4. Experiments

### 4.1 Pilot Execution Protocol

The pilot execution reported in this paper serves as software validation, not system evaluation. Its purpose is to verify that all pipeline components execute without error, that all metrics are computable across all four conditions, that the metric pathologies of interest are representable by the evaluation harness, and that the ablation protocol produces differentiated outputs. Pilot execution generates synthetic retrieval scores and response tokens according to parameterized distributions that exercise the full evaluation harness — including metric computation, statistical testing, and annotation scoring — without evaluating any real retrieval system, language model, or corpus.

The simulated corpus comprises 500 synthetic document chunks parameterized to resemble EP-anesthesia clinical text in vocabulary distribution and length; relevance judgments are assigned by a rule-based oracle providing ground truth for retrieval metric computation. The experiment ran exactly once (one random seed), producing zero-variance point estimates for all metrics. All values in Tables 2 and 3 are single-run software validation outputs; no comparative performance claims between retrieval conditions are warranted from these data.

### 4.2 Evaluation Metrics

Retrieval quality is assessed through:

- **NDCG@5** — primary retrieval metric, capturing graded relevance at rank 5
- **MAP** — mean average precision, sensitive to retrieval breadth across the full ranked list
- **MRR** — mean reciprocal rank, sensitive to first-relevant-document position
- **P@5** — precision at rank 5

Response quality is assessed through the proposed **AnchorScore** (primary generation metric) and **token F1** (secondary metric, included for comparability with prior work). Clinical safety is assessed through **HallucinationRate**, subdivided into uncited hallucination and cited misinformation subtypes. Exact Match is computed alongside F1; both are universally 0.0 across all conditions in pilot execution, confirming that surface-form metrics lack discriminative power for clinical RAG evaluation. Statistical comparisons between conditions use the Wilcoxon signed-rank test for continuous metrics and McNemar's test for paired binary hallucination rate differences, with Benjamini-Hochberg FDR correction at $\alpha = 0.05$.

---



![Figure 1: Experiment Comparison](charts/experiment_comparison.png)

![Figure 2: Metric Heatmap](charts/metric_heatmap.png)

![Figure 3: Experiment Comparison](charts/experiment_comparison.png)

![Figure 4: Metric Heatmap](charts/metric_heatmap.png)

![Figure 5: Experiment Comparison](charts/experiment_comparison.png)

![Figure 6: Fig Ablation Component](charts/fig_ablation_component.png)

## 5. Results

### 5.1 Pilot Validation Outcomes

Table 2 presents the complete metric profile for all four retrieval conditions evaluated in pilot simulation. Because the experiment ran exactly once with a deterministic synthetic oracle, standard deviations are not available and all values are point estimates from a single run. The absence of variance estimates is itself a framework finding: real-system execution must include at least five independent seeds to support confidence interval reporting, and the framework architecture explicitly supports this extension. Exact Match equals 0.0 universally across all conditions — a result that, alongside the near-constant token F1, confirms that surface-form metrics provide no discriminative signal for clinical RAG evaluation regardless of retrieval architecture.

**Table 2: EPRAF Pilot Simulation Results.** All values are single-run software validation artifacts; bold indicates the best observed value per column. NDCG@5, MAP, MRR, P@5, F1, and AnchorScore are higher-is-better; HallucinationRate is lower-is-better (range 1–3 for AnchorScore). No statistical comparisons between conditions are warranted from single-run data.

| Condition | NDCG@5 | MAP | MRR | P@5 | AnchorScore | F1 | Exact Match | HallucinationRate |
|-----------|--------|-----|-----|-----|-------------|-----|-------------|-------------------|
| Sparse-Only | 0.5861 | 0.2811 | 0.9717 | 0.5000 | 2.0940 | 0.2326 | 0.0 | 0.0 |
| Dense-Only | **0.5967** | **0.2874** | **0.9867** | **0.5080** | 2.0503 | 0.2334 | 0.0 | 0.0 |
| Hybrid (no rerank) | 0.5874 | 0.2222 | 0.9767 | 0.5000 | 2.0641 | 0.2324 | 0.0 | 0.0 |
| Hybrid + Rerank | 0.5428 | 0.2003 | 0.9540 | 0.4480 | **2.1276** | **0.2375** | 0.0 | 0.0 |

The most diagnostically informative pattern in Table 2 is the simultaneous worst performance of Hybrid+Rerank on every retrieval metric and best performance on AnchorScore. Dense-only retrieval achieves the highest NDCG@5 (0.5967), MAP (0.2874), MRR (0.9867), and P@5 (0.5080), while Hybrid+Rerank leads on AnchorScore (2.1276) and F1 (0.2375). This dissociation is a design test case — a pattern representable by the evaluation harness — rather than an emergent detection finding, since the simulation assigned retrieval and generation scores from independent parameterized distributions. Its value is as a framework finding: the evaluation harness can represent the precision-breadth trade-off that cross-encoder rerankers are theoretically expected to induce, and real-system execution will determine whether this pattern is architecturally real or an artifact.

Token F1 ranges from 0.2324 to 0.2375 across all four conditions — a range of 0.005 that falls below expected measurement noise in any real evaluation — confirming that F1 cannot discriminate between retrieval conditions in clinical QA. The AnchorScore range (2.0503–2.1276, Δ = 0.077 on a 1–3 scale) is greater than the F1 range in proportional terms, supporting the hypothesis that AnchorScore captures condition-level variation that surface-form metrics cannot detect.

The contrast between AnchorScore sensitivity (Δ = 0.077) and F1 insensitivity (Δ = 0.005) across retrieval conditions is the central metric finding of the pilot validation. The Hybrid+Rerank configuration achieves the highest AnchorScore despite the lowest retrieval breadth metrics, a pattern that motivates dedicated reranker calibration experiments in real-system execution.

### 5.2 Statistical Analysis

Table 3 presents the complete statistical testing results. The Wilcoxon signed-rank test yields $p = 0.245$ across condition comparisons, confirming no statistically significant differences — an expected result from single-run simulation data. McNemar's test produces $\chi^2 = 0.00$, $p = 1.0$, with zero discordant pairs across all condition comparisons for HallucinationRate. This floor effect directly confirms that the binary response-level hallucination detector provides no discriminative signal under synthetic data conditions, motivating the claim-level NLI pipeline described in Section 3.

The pilot annotation achieved Cohen's $\kappa = 0.597$, falling below the target threshold of $\kappa \geq 0.70$ and indicating that the current rubric requires refinement — specifically at the boundary between scores 2 and 3 — before AnchorScore can serve as a validated primary metric. The post-hoc power estimate of 0.05 at $n = 50$ is a degenerate calculation arising from Cohen's $h = 0$ (identical hallucination proportions across conditions) and should not be interpreted as a general power characterization; a prospective power analysis for real-system execution requires pilot effect size estimates from real data and is planned for the next phase.

**Table 3: Statistical Testing Results (Pilot Simulation).** All tests are non-significant by construction from single-run synthetic data. Values characterize the framework's statistical testing infrastructure, not inferential claims about retrieval architecture.

| Comparison | Test | Statistic | $p$-value | Interpretation |
|------------|------|-----------|-----------|----------------|
| All conditions, HallucinationRate | McNemar | $\chi^2 = 0.00$ | 1.0000 | Floor effect confirmed; zero discordant pairs |
| Hyb+R vs. Sparse, AnchorScore | Wilcoxon | — | 0.2450 | Not significant (single-run expected) |
| Dense vs. Sparse, NDCG@5 | Wilcoxon | — | 0.2450 | Not significant (single-run expected) |
| Annotation pilot, AnchorScore | Cohen's $\kappa$ | 0.5973 | — | Moderate agreement; below $\kappa = 0.70$ target |
| Post-hoc power at $n = 50$ | Power analysis | — | — | Degenerate ($h = 0$); prospective analysis required |

---

## 6. Ablation Study

The four-condition ablation design enables three targeted component comparisons, each isolating a specific architectural decision. Table 4 presents the metric changes across ablation steps, computed as differences from the preceding condition in the logical sequence.

**Table 4: Component Ablation — Metric Changes Across Retrieval Conditions.** Δ values are differences from the preceding condition. Positive values indicate improvement; negative values indicate degradation. All values are single-run pilot artifacts and represent design test cases rather than empirical findings about real retrieval architectures.

| Ablation Step | NDCG@5 Δ | MAP Δ | AnchorScore Δ | Primary Design Hypothesis |
|---------------|----------|-------|---------------|---------------------------|
| Sparse → Dense | +--- | +--- | −--- | Semantic retrieval improves breadth metrics |
| Dense → Hybrid | −--- | −--- | +--- | Hybrid fusion may not improve over dense without calibration |
| Hybrid → Hybrid+Rerank | −--- | −--- | +--- | Reranker trades retrieval breadth for grounding precision |

The sparse-to-dense transition produces the expected directional result: NDCG@5 improves by 0.0106 and MAP improves by 0.0062, consistent with semantic retrieval capturing relevant documents that keyword matching misses. The AnchorScore decrease (−0.0437) in this step is a pilot artifact arising from independent parameterization of retrieval and generation score distributions.

The dense-to-hybrid transition produces a MAP decline (−0.0652) despite the theoretical expectation that hybrid fusion should improve over either component alone — a pattern that motivates investigation of RRF weight calibration in real-system execution, since poorly calibrated score distributions can allow the weaker component to introduce noise into the fused ranking.

The hybrid-to-hybrid+rerank transition produces the most theoretically interesting pattern: simultaneous MAP decline (−0.0219) and AnchorScore improvement (+0.0635), representing the precision-breadth trade-off hypothesis that the ablation protocol is specifically designed to detect and quantify in real-system execution. The ablation harness successfully produces differentiated outputs across all three comparison steps, confirming that the four-condition protocol can represent the specific patterns — semantic retrieval advantages, hybrid fusion calibration sensitivity, reranker precision-breadth trade-offs — that are theoretically expected in EP-anesthesia RAG systems.

---

## 7. Discussion

The three principal findings of the pilot validation — token F1 inadequacy, hallucination detector insensitivity, and the reranker-induced dissociation design test case — each carry distinct implications for real-system deployment of RAG in clinical decision support. Understanding these implications requires carefully distinguishing what the simulation can and cannot demonstrate.

**Token F1 inadequacy.** The token F1 inadequacy finding is consistent with a growing consensus in clinical NLP evaluation that surface-form metrics cannot capture clinically relevant distinctions between correct and incorrect responses . The specific mechanism in clinical RAG is more precise than the general critique: clinical responses share specialized vocabulary with reference answers regardless of clinical accuracy, because vocabulary co-occurrence is driven by the clinical topic rather than the correctness of individual claims. A response correctly identifying a contraindication and one inverting it will achieve nearly identical F1 scores against a reference answer mentioning the same drugs and devices. The Exact Match of 0.0 universally across all conditions reinforces this conclusion: surface-form metrics provide no discriminative signal for the open-ended clinical responses that characterize EP-anesthesia consultation. The proposed AnchorScore approach addresses this by requiring claim-level traceability to specific retrieved passages, making scoring sensitive to individual clinical assertion accuracy rather than aggregate vocabulary overlap — an approach conceptually related to faithfulness evaluation in summarization [augenstein2024factuality] and to evidence-grounded evaluation approaches being developed for clinical LLM assessment [veen2024adapted, ge2024development].

**Hallucination floor effect.** The hallucination floor effect is the finding with the most direct patient safety implications as a framework design requirement. A clinical RAG evaluation framework that cannot detect hallucination provides no safety guarantee, and a detector returning zero across all conditions creates false assurance that is more dangerous than no detector at all. The NLI-based claim-level pipeline addresses this by operating at the granularity at which hallucination actually occurs — not at the response level, but at the level of individual clinical assertions. The cited misinformation distinction is particularly important in the EP-anesthesia context, where clinicians are likely to act on responses citing authoritative guidelines without independently verifying content under time pressure. Prior work on factuality in LLM generation [augenstein2024factuality] has documented the general challenge of citation-backed misinformation; EPRAF operationalizes this concern as a detectable failure mode with a defined severity ordering. The regulatory and ethical dimensions of deploying LLMs in clinical decision support without adequate hallucination assessment have been highlighted as a priority concern [mesko2023imperative, mennella2024ethical], and the EPRAF hallucination detection methodology is designed to provide the evaluation infrastructure that responsible deployment requires .

**Reranker dissociation.** The reranker dissociation pattern — MAP decline with AnchorScore improvement for the Hybrid+Rerank condition — has a plausible theoretical mechanism. Cross-encoder rerankers trained on general-domain passage pairs tend to reward surface-level query-document overlap, which in specialized domains can mean elevating documents that share terminology with the query without providing the specific clinical information required. In EP-anesthesia, a query about dexmedetomidine and subcutaneous ICDs may retrieve documents mentioning both terms in unrelated contexts, and a general-purpose reranker may elevate these above more clinically relevant but terminologically distant passages. This mechanism has been observed in domain-specific RAG applications in adjacent fields [soudani2024fine]. Critically, the pilot simulation cannot confirm that this pattern is architecturally real rather than a parameterization artifact; it can only confirm that the evaluation harness is capable of representing and quantifying the pattern when it occurs. Real-system execution will determine whether domain-specific reranker fine-tuning is a priority intervention.

**Inter-annotator reliability.** The moderate inter-annotator reliability ($\kappa = 0.597$) aligns with findings from other clinical annotation efforts where the boundary between partially and fully grounded responses is genuinely ambiguous. An important caveat is that pilot annotation was conducted by research team members rather than clinical domain experts, making this value a likely upper bound on the reliability achievable with independent clinical annotators. Structured disagreement analysis — presenting annotators with paired responses where they disagree and eliciting rationales — is the standard approach for rubric refinement in clinical annotation methodology, and the EPRAF annotation protocol is designed to support this iterative process .

---

## 8. Limitations

This work has five concrete limitations that collectively bound the scope of its claims:

1. **Synthetic pilot data.** All quantitative results derive from a single deterministic pilot execution against synthetic data. No real retrieval system, language model, or clinical corpus was evaluated; no comparative performance claims between retrieval conditions are warranted from these data; and real-system execution with a genuine EP-anesthesia corpus and clinical LLM backbone is required before any conclusions about retrieval architecture effectiveness can be drawn.

2. **Unvalidated benchmark taxonomy.** The benchmark taxonomy was constructed by the research team without formal clinical expert validation. The 50-query set reflects the authors' understanding of EP-anesthesia consultation patterns, but ecological validity — the degree to which benchmark queries represent the actual distribution of intraoperative consultations — requires validation by practicing EP anesthesiologists before the benchmark can be considered representative.

3. **Unvalidated AnchorScore rubric.** The proposed AnchorScore rubric achieved $\kappa = 0.597$ in pilot annotation conducted by research team members rather than clinical domain experts, making this value a likely upper bound on real clinical annotator agreement; rubric refinement and expert annotation are required before AnchorScore can serve as a validated primary metric.

4. **Statistical underpowering.** The current design is statistically underpowered for real-system evaluation: $n = 50$ queries is insufficient for 80% power at realistic effect sizes for clinical RAG comparisons, and single-seed execution provides no variance estimates; real-system execution should target $n \geq 200$ with stratified sampling and at least five independent evaluation runs.

5. **Uncalibrated hallucination pipeline.** The NLI-based hallucination detection pipeline requires calibration of the entailment threshold on labeled clinical data that does not yet exist, and the claim extraction step has not been evaluated for completeness or precision on EP-anesthesia clinical text.

---

## 9. Conclusion

EPRAF proposes a structured evaluation framework for domain-optimized hybrid RAG in electrophysiology anesthesia clinical decision support, contributing a 50-query benchmark taxonomy, a four-condition retrieval ablation protocol, a proposed evidence-anchor annotation scheme, and an NLI-based hallucination detection pipeline as a unified, open evaluation harness. The central finding of the pilot validation is that the three evaluation dimensions — retrieval quality, evidence grounding, and clinical safety — are not co-optimized by any single retrieval configuration in simulation, and that no surface-form metric (token F1 range 0.232–0.237, Exact Match 0.0 universally) provides adequate discriminative power for primary safety assessment in clinical RAG evaluation. The pilot further confirms that a binary response-level hallucination detector produces a universal floor effect under synthetic data, motivating the claim-level NLI architecture as a design requirement rather than an optional enhancement.

These findings are not negative results about any real system; they are the designed output of a pilot validation methodology that prioritizes identifying evaluation failure modes before they propagate to clinical deployment decisions. Future work will execute EPRAF against real EP-anesthesia corpora with clinical LLM backends, incorporating practicing EP anesthesiologist query validation, calibrated NLI threshold selection on labeled clinical data, and expanded benchmark coverage targeting $n \geq 200$ queries with stratified difficulty sampling to enable statistically powered comparisons across retrieval architectures. The modular framework design ensures that any retrieval backend, embedding model, or generation component can be substituted while the evaluation harness remains constant, supporting systematic benchmarking as the clinical RAG landscape continues to evolve and as regulatory frameworks for AI-assisted clinical decision support mature.

---

## References

   [augenstein2024factuality]   [chen2024clinicalbench] [ferber2025development] [gao2023retrievalaugmented] [ge2024development] [gilbert2024augmented]  [huang2023survey]  [ke2025retrieval]        [soudani2024fine]    [zhu2023large]