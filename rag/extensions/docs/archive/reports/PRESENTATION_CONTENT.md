# RAG Paper Reproduction - Presentation Content & Structure

## Presentation Overview

**Duration**: 20 minutes
**Format**: PowerPoint (manual creation from this content)
**Audience**: Course instructors + peers
**Goal**: Demonstrate reproduction methodology, findings, and extensions

---

## Slide-by-Slide Content

### SECTION 1: INTRODUCTION (3-4 minutes)

---

#### Slide 1: Title Slide

**Title**: Retrieval-Augmented Generation for Knowledge-Intensive NLP
**Subtitle**: Paper Reproduction & Ablation Studies
**Author**: Lewis et al., 2020 (arXiv:2005.11401)
**Course**: [Your course name]
**Date**: [Presentation date]
**Student**: [Your name]

**Visual**: RAG paper title + logo/icon

---

#### Slide 2: What is RAG?

**Title**: Retrieval-Augmented Generation (RAG)

**Content**:
RAG combines two types of knowledge:
- **Parametric Memory**: Pre-trained seq2seq model (BART-large, 400M params)
- **Non-Parametric Memory**: External knowledge base (21M Wikipedia passages)

**Key Innovation**:
- Traditional models rely only on parameters trained on data
- RAG adds retrieval mechanism to access up-to-date, factual information
- Enables updating knowledge without retraining

**Analogy**: "Open-book exam" vs "closed-book exam" for language models

**Visual**:
- Left: Traditional LM (just model parameters)
- Right: RAG (model + Wikipedia database)
- Arrow showing retrieval connection

---

#### Slide 3: RAG Architecture

**Title**: How RAG Works (3-Step Process)

**Content**:

**Step 1: Encode Query**
- Question encoder (DPR-BERT) converts question → 768-dim vector
- Example: "Who painted the Mona Lisa?" → [0.23, -0.45, ...]

**Step 2: Retrieve Documents**
- Maximum Inner Product Search (MIPS) via FAISS index
- Find top-k most relevant Wikipedia passages
- 21M passages indexed, returns top-5 in milliseconds

**Step 3: Generate Answer**
- Generator (BART) conditions on question + retrieved docs
- Marginalizes over all retrieved documents
- Outputs final answer: "Leonardo da Vinci"

**Visual**:
- Flow diagram: Query → Encoder → MIPS → Retriever → Generator → Answer
- Show example Wikipedia passages in middle
- Include dimensionality labels (768-dim, 21M docs, top-5)

---

#### Slide 4: RAG-Sequence vs RAG-Token

**Title**: Two RAG Variants

**Content**:

**RAG-Sequence**:
- Uses **same** retrieved documents for entire answer
- Marginalizes: p(y|x) = Σ p(y|x,z) p(z|x)
- Good for: Consistent, focused answers
- Paper result: 44.5% EM on Natural Questions

**RAG-Token**:
- Can use **different** documents per token
- Marginalizes: p(y|x) = Π Σ p(yi|x,z,y<i) p(z|x)
- Good for: Combining information from multiple sources
- Paper result: 44.1% EM on Natural Questions

**Key Difference**: Document selection happens once (Sequence) vs per-token (Token)

**Visual**:
- Two parallel diagrams showing document usage
- RAG-Sequence: Single doc set → all tokens
- RAG-Token: Different doc sets → each token
- Mathematical formulas for each

---

### SECTION 2: REPRODUCTION METHODOLOGY (4-5 minutes)

---

#### Slide 5: Evaluation Setup

**Title**: Reproduction Methodology

**Content**:

**Datasets** (4 open-domain QA benchmarks):
- Natural Questions (NQ): 6,515 dev questions
- TriviaQA: 5,359 dev questions
- WebQuestions: 944 dev questions
- CuratedTrec: 694 dev questions

**Metrics**:
- **Exact Match (EM)**: Answer string matches exactly
- **F1 Score**: Token-level overlap

**Evaluation Modes**:
1. **Retrieval-only**: Precision@k (% of questions with answer in top-k)
2. **End-to-end**: Full generation quality (EM + F1)

**Note**: Paper uses test sets (not public), we use dev sets

**Visual**:
- Table showing 4 datasets with question counts
- Icons for EM (checkmark) and F1 (partial match)

---

#### Slide 6: Technical Infrastructure

**Title**: Implementation & Infrastructure

**Content**:

**Base Implementation**:
- HuggingFace Transformers (transformers>=4.35.0)
- Pre-trained models: facebook/rag-{sequence,token}-nq
- Python 3.11, PyTorch 2.0+

**Challenge: Resource Requirements**:
- 21M Wikipedia passages (~70GB)
- FAISS index with IVF+PQ compression (~36GB RAM)
- Full evaluation: ~30-35 minutes per model+dataset

**Solution: Cloud Execution**:
- Modal.com for scalable GPU/CPU compute
- 4 persistent volumes (wiki_dpr, faiss_index, models, results)
- Local testing with subsets (10/161 files, ~1.3M passages)

**Visual**:
- Architecture diagram: Local (dev/test) → Modal (full runs) → Results
- Icons for volumes/storage
- Resource requirements as infographic

---

#### Slide 6b: Evaluation Pipeline (Mermaid)

**Title**: Evaluation Pipeline (Local + Modal)

**Content**:

```mermaid
flowchart LR
  subgraph Local
    A[DPR eval datasets] --> B[download_dpr_eval.py / prepare_dpr_eval.sh]
    B --> C[extensions/local/data/dpr_data]
    C --> D[run_eval.py / eval_rag.py]
    D --> E[extensions/results/phase_a_local]
  end
  subgraph Modal
    C -->|upload| F[dpr-data-volume]
    G[wiki_dpr + FAISS index] --> H[modal_rag_eval.py]
    I[hf-model-cache] --> H
    F --> H
    H --> J[evaluation-results volume]
  end
  J --> K[extensions/results/phase_a]
  K --> L[parse_results.py]
  L --> M[table1_results.json]
  L --> N[plot_results.py -> figures]
```

**Visual**:
- Render Mermaid to a clean pipeline diagram
- Use two swimlanes: Local vs Modal

---

#### Slide 7: Critical Configuration Details

**Title**: Alignment with Paper Methodology

**Content**:

**Index Configuration** (Updated Jan 24, 2026):
- ✅ **Now**: Pre-built compressed index (`psgs_w100.nq.compressed`)
- ✅ IVF+PQ compression matching paper
- ✅ 36GB memory footprint
- ✅ Eliminates 60-90 min rebuild, saves $3-5
- ❌ **Before**: Manual HNSW build (incorrect)

**Generation Parameters**:
- num_beams=4 (beam search)
- min_length=5 tokens (prevent trivial answers)
- max_length=50 tokens
- early_stopping=False

**Bug Fixes Applied** (Phase A):
- Removed bad_words_ids parameter (caused 1-token bug)
- Fixed min_length from 1→5
- Verified datasets==3.6.0 (not 4.x)

**Visual**:
- Before/After comparison of index config
- Checkmarks for correct configuration
- Timeline showing Jan 24 methodology update

---

#### Slide 8: Phase A Results - Table 1 Reproduction

**Title**: Reproduction Results vs Paper

**Content**:

| Model | Dataset | Our EM | Paper EM | Delta |
|-------|---------|--------|----------|-------|
| **RAG-Sequence** | NQ | 18.4% | 44.5% | **-26.1** |
| | TriviaQA | 8.1% | 56.8% | **-48.7** |
| | WebQuestions | 5.7% | 68.0% | **-62.3** |
| **RAG-Token** | NQ | 33.9% | 44.1% | -10.2 |
| | TriviaQA | 19.8% | 55.2% | -35.4 |
| | WebQuestions | 13.5% | 66.1% | -52.6 |

**Key Findings**:
1. Significant performance gap (10-62 points below paper)
2. RAG-Token outperforms RAG-Sequence by 10-15 points
3. Paper shows them roughly equal (both ~44% on NQ)
4. **Something is fundamentally wrong with RAG-Sequence**

**Note**: Expected dev vs test delta: ±2-5%, not 10-62 points

**Visual**:
- Color-coded table (red for large gaps, yellow for medium)
- Bar chart showing our results vs paper side-by-side

---

### SECTION 3: ROOT CAUSE ANALYSIS (5-6 minutes)

---

#### Slide 9: Investigating the Performance Gap

**Title**: Diagnostic Phase - Identifying the Problem

**Content**:

**Hypotheses to Test**:
1. ❓ Retrieval failure (index/DPR issue)
2. ❓ Generation failure (BART decoding issue)
3. ❓ Dataset version mismatch
4. ❓ Configuration error

**Approach**:
- ✅ Inspect actual predictions (qualitative)
- ✅ Quantify error patterns (statistical)
- ⏸️ Retrieval-only evaluation (deferred)
- ✅ FP16 precision test (completed)

**Cost-Conscious Strategy**:
- Start with FREE analysis of existing results
- Only run Modal evaluations after clear hypothesis

**Result**: Root cause identified with $0 spent

**Visual**:
- Diagnostic flowchart
- Checkmarks for completed steps
- Hourglass/pause icons for deferred tests

---

#### Slide 10: The Smoking Gun - Prediction Examples

**Title**: RAG-Sequence Generation is Broken

**Content**:

**RAG-Sequence Predictions** (18.4% EM):
```
Question 1: "the..."
Question 2: "(...  "
Question 3: ",,,,"
Question 4: ", and, and"
Question 5: ". and the the"
Question 6: "p. and."
Question 7: "r. m."
```

**RAG-Token Predictions** (33.9% EM):
```
Question 1: "linda kaye davis" ✓
Question 2: "Straits of mackinac" ✓
Question 3: "jim steinman" ✓
Question 4: "louvre museum in paris" ✓
Question 5: "cyndi lauper" ✓
Question 6: "the attorney general" ✓
Question 7: "foxborough, massachusetts" ✓
```

**Observation**: RAG-Sequence generates garbage punctuation, not answers

**Visual**:
- Side-by-side comparison with red X for bad, green check for good
- Highlight the absurd outputs in RAG-Sequence
- Make it visually striking (this is the "aha!" slide)

---

#### Slide 11: Quantitative Analysis - The Bug by Numbers

**Title**: Statistical Evidence (NQ Dataset, n=6,515)

**Content**:

| Error Type | RAG-Sequence | RAG-Token | Ratio |
|------------|--------------|-----------|-------|
| Punctuation-only (",,," etc) | 332 (5.1%) | 60 (0.9%) | **5.7×** |
| Repeated punctuation ("...", ",,") | 899 (13.8%) | 1 (0.0%) | **899×** |
| Very short (≤2 words) | 2,820 (43.3%) | 3,128 (48.0%) | 0.9× |

**Key Insight**:
- RAG-Sequence generates **5-6× more garbage punctuation**
- Explains the 15-point EM gap (18.4% vs 33.9%)
- Both models produce short answers, but only Sequence produces nonsense

**Conclusion**: RAG-Sequence generation/decoding is fundamentally broken

**Visual**:
- Bar chart showing error type distributions
- Pie charts comparing the two models
- Use red for RAG-Sequence errors, green for RAG-Token

---

#### Slide 12: Technical Root Cause Hypothesis

**Title**: Why is RAG-Sequence Failing?

**Content**:

**What We Know**:
- ✅ Both models use identical generation parameters
- ✅ Both retrieve from same FAISS index
- ✅ RAG-Token works, RAG-Sequence doesn't
- ✅ min_length=5 parameter appears ignored by RAG-Sequence

**Leading Hypothesis**: RagSequenceForGeneration Bug
- RAG-Sequence uses unique marginalization over documents
- Possible bug in transformers>=4.35.0 implementation
- Could be related to:
  - Document marginalization logic
  - FP16 precision (default: enabled)
  - Tokenizer decoding differences

**Alternative Hypothesis**: Missing Generation Parameter
- Paper mentions "Thorough Decoding" for Sequence
- May require specific parameter not in documentation

**Status**: FP16 disabled fixes garbage outputs; gap to paper remains

**Visual**:
- Code snippet showing identical generation calls
- Flowchart of generation process with potential bug location highlighted
- Question mark icon for unknowns

---

#### Slide 13: Reproducibility Lessons Learned

**Title**: What This Teaches Us About Reproducibility

**Content**:

**Challenges Encountered**:

1. **Implementation Details Matter**
   - Identical API calls, different outcomes
   - Hidden bugs in library implementations
   - Parameter defaults may not match paper

2. **Dev vs Test Set Access**
   - Paper uses private test sets
   - Results not directly comparable
   - But 10-62 point gaps exceed normal variance

3. **Resource Requirements**
   - 21M passages require cloud infrastructure
   - Local testing crucial but insufficient
   - Cost-benefit analysis for full runs ($1-2 each)

4. **Documentation is Critical**
   - Systematic logging saved debugging time
   - Prediction inspection revealed bug immediately
   - Methodology changes must be documented

**Takeaway**: Even with official implementation, reproduction is non-trivial

**Visual**:
- Icons for each challenge type
- Checklist format
- "Lesson learned" callout boxes

---

### SECTION 4: EXTENSIONS (Ablation Studies) (4-5 minutes)

---

#### Slide 14: Extension Goals

**Title**: Research Questions for Ablation Studies

**Content**:

**Given FP16 sensitivity**: Focus extensions on stable baseline (RAG-Token)

**Research Questions**:

1. **K-Value Ablation**: How does retrieval depth affect performance?
   - Test k ∈ {1, 3, 5, 10, 20}
   - Expected: Diminishing returns after optimal k
   - Paper shows k=5 is standard, but is it optimal?

2. **Generation Parameter Ablation**: Can we improve generation quality?
   - num_beams ∈ {2, 4, 8}
   - min_length ∈ {1, 3, 5, 10}
   - Which settings maximize EM/F1?

3. **Failure Mode Analysis**: Where does RAG fail?
   - Classify errors: retrieval vs generation
   - Identify patterns in failures
   - Guide future improvements

4. **Complete Dataset Coverage**: Full Table 1 reproduction
   - Add missing CuratedTrec evaluation
   - Systematic comparison across all 4 datasets

**Visual**:
- Four quadrants for four extensions
- Icons representing each (magnifying glass, slider, pie chart, table)
- "Focus on RAG-Token" banner

---

#### Slide 15: Extension 1 - K-Value Ablation

**Title**: How Many Documents Should RAG Retrieve?

**[PLACEHOLDER - To be filled after running experiments]**

**Content Template**:

**Experimental Setup**:
- Model: RAG-Token-NQ
- Dataset: Natural Questions dev set
- Test k ∈ {1, 3, 5, 10, 20}
- Fixed: num_beams=4, min_length=5

**Results**:

| k | Exact Match | F1 Score | Eval Time |
|---|-------------|----------|-----------|
| 1 | [X]% | [Y]% | [T] min |
| 3 | [X]% | [Y]% | [T] min |
| 5 | [X]% | [Y]% | [T] min |
| 10 | [X]% | [Y]% | [T] min |
| 20 | [X]% | [Y]% | [T] min |

**Findings**:
- Optimal k: [X]
- Performance gain (k=1 → k=optimal): +[X]% EM
- Diminishing returns observed after k=[X]
- Aligns/Differs from paper's choice of k=5 because [reason]

**Visual**:
- Line plot: EM and F1 vs k
- Mark optimal k with annotation
- Show paper's default (k=5) as reference line

---

#### Slide 16: Extension 1 - K-Value Insights

**Title**: Understanding Retrieval Depth Trade-offs

**[PLACEHOLDER - Analysis of k-value results]**

**Content Template**:

**Why does performance change with k?**

**Low k (1-3)**:
- Pros: [Based on results]
- Cons: [Based on results]
- Use case: [When appropriate]

**Medium k (5-10)**:
- Pros: [Based on results]
- Cons: [Based on results]
- Use case: [When appropriate]

**High k (15-20)**:
- Pros: [Based on results]
- Cons: [Based on results]
- Use case: [When appropriate]

**Practical Recommendation**:
- For Natural Questions: k=[optimal value] provides best EM/F1 balance
- Computational trade-off: [analysis of speed vs quality]

**Visual**:
- Three-column comparison (Low/Medium/High k)
- Trade-off visualization (accuracy vs speed)
- Recommendation callout box

---

#### Slide 17: Extension 2 - Generation Parameter Ablation

**Title**: Optimizing Answer Generation

**[PLACEHOLDER - To be filled after running experiments]**

**Content Template**:

**Experimental Design**:
- Grid search over:
  - num_beams: {2, 4, 8}
  - min_length: {1, 3, 5, 10}
- 12 total configurations
- Strategy: Local subset first → Modal for top-3 configs

**Subset Results** (local, 100 questions):

| num_beams | min_length=1 | min_length=3 | min_length=5 | min_length=10 |
|-----------|--------------|--------------|--------------|---------------|
| 2 | [X]% | [X]% | [X]% | [X]% |
| 4 | [X]% | [X]% | [X]% | [X]% |
| 8 | [X]% | [X]% | [X]% | [X]% |

**Full Dataset Results** (Modal, top-3 configs):
1. Best: num_beams=[X], min_length=[X] → **[X]% EM** (+[delta] vs baseline)
2. Second: num_beams=[X], min_length=[X] → **[X]% EM**
3. Third: num_beams=[X], min_length=[X] → **[X]% EM**

**Visual**:
- Heatmap showing EM scores for all 12 configs
- Bar chart comparing top-3 configs to baseline

---

#### Slide 18: Extension 3 - Failure Mode Analysis

**Title**: Where Does RAG Fail?

**[PLACEHOLDER - To be filled after analysis]**

**Content Template**:

**Error Classification**:

**Retrieval Failures** ([X]% of total errors):
- Gold answer NOT in top-k retrieved documents
- Example questions: [Show 2-3 examples]
- Common patterns: [Observed patterns]

**Generation Failures** ([Y]% of total errors):
- Gold answer IN top-k documents, but generation failed
- Example questions: [Show 2-3 examples]
- Common patterns: [Observed patterns]

**Correct** ([Z]% of total):
- Answer retrieved and generated correctly
- [Analysis of success patterns]

**Key Insight**:
- [X]% of errors could be fixed by better retrieval
- [Y]% require better generation
- Guides future improvement priorities

**Visual**:
- Pie chart showing error breakdown
- Example boxes for each category
- Sankey diagram (questions → retrieval → generation → outcome)

---

#### Slide 19: Extension 4 - Complete Dataset Coverage

**Title**: Systematic Evaluation Across All Benchmarks

**[PLACEHOLDER - After CuratedTrec runs]**

**Content Template**:

**Complete Table 1 - RAG-Token Results**:

| Dataset | Dev Size | Our EM | Paper EM | Gap |
|---------|----------|--------|----------|-----|
| NQ | 6,515 | 33.9% | 44.1% | -10.2 |
| TriviaQA | 5,359 | 19.8% | 55.2% | -35.4 |
| WebQuestions | 944 | 13.5% | 66.1% | -52.6 |
| CuratedTrec | 694 | **[X]%** | 45.5% | **[delta]** |

**Observations**:
- Performance varies significantly across datasets
- [Dataset X] shows smallest gap: [reason]
- [Dataset Y] shows largest gap: [reason]
- Pattern suggests: [analysis]

**Dataset Characteristics**:
- NQ: [Brief description + why results are X]
- TriviaQA: [Brief description + why results are X]
- WebQuestions: [Brief description + why results are X]
- CuratedTrec: [Brief description + why results are X]

**Visual**:
- Updated bar chart with all 4 datasets
- Gap visualization (our vs paper)
- Table with color-coding by gap size

---

### SECTION 4B: PHASE B (FINETUNING) (3-4 minutes)

---

#### Slide 19b: Phase B Overview - MS-MARCO Finetuning

**Title**: Phase B Scope (Table 3 Reproduction)

**Content**:

**Goal**: Reproduce Table 3 from the RAG paper (MS-MARCO finetuning)

**Dataset**:
- MS-MARCO (clean subset available locally)
- ~727 usable QA pairs after filtering (from 5,000 samples)

**Method**:
- LoRA finetuning on `facebook/rag-token-nq`
- 3 epochs, small batch, low compute
- Compare zero-shot vs finetuned EM/F1 on held-out split

**Why LoRA**:
- Fast + cheap on limited data
- Minimal GPU memory footprint
- Reproducible on T4-class GPUs

**Visual**:
- Pipeline: MS-MARCO → LoRA finetune → merged checkpoint → evaluation
- Highlight “Phase B = finetuning extension” banner

---

#### Slide 19c: Phase B Status & Results

**Title**: Phase B Progress & Metrics

**Content**:

**Current status**:
- ✅ MS-MARCO subset prepared (727 clean pairs)
- ⏳ LoRA finetuning run (pending or in progress)
- ⏳ Evaluation on test split (pending)

**Results template**:

| Model | EM | F1 | Delta |
|-------|----|----|-------|
| Zero-shot (rag-token-nq) | [X]% | [Y]% | — |
| LoRA finetuned | [X]% | [Y]% | +[Δ] |

**Key takeaway (expected)**:
- Finetuning should improve EM/F1 by ~5-15 points on MS-MARCO

**Visual**:
- Before/after bar chart (EM, F1)
- Training curve (if available)

---

### SECTION 5: CONCLUSIONS (2-3 minutes)

---

#### Slide 20: Key Findings Summary

**Title**: What We Learned from This Reproduction

**Content**:

**1. Reproducibility is Hard**
- Found critical FP16 precision bug in RAG-Sequence
- 5-6× more garbage outputs in FP16; fixed by disabling FP16
- Even with official code, hidden bugs exist

**2. Systematic Evaluation Reveals Issues**
- Qualitative inspection (example predictions) found bug immediately
- Quantitative analysis (error type distribution) confirmed it
- Cost-effective approach: analyze first, run experiments second

**3. Ablation Studies Provide Insights**
- K-value: [Key finding about optimal retrieval depth]
- Generation params: [Key finding about num_beams/min_length]
- Failure modes: [Key finding about error types]

**4. Performance Gaps Remain**
- 10-52 point gaps across datasets
- Dev vs test set difference insufficient to explain
- Suggests additional configuration or version mismatches

**Visual**:
- Four key findings with icons
- Checklist format
- "Lessons learned" theme

---

#### Slide 21: Novel Contributions

**Title**: What We Added Beyond Paper Reproduction

**Content**:

**Our Extensions**:

1. **Generation Parameter Ablation** (NEW)
   - Paper doesn't systematically explore num_beams/min_length
   - We found: [optimal configuration]
   - Improvement: +[X]% EM over baseline

2. **Failure Mode Classification** (NEW)
   - Quantified retrieval vs generation error sources
   - Identified: [X]% retrieval, [Y]% generation
   - Guides future work priorities

3. **Comprehensive RAG-Sequence Bug Analysis** (NEW)
   - Documented 5-6× garbage output rate
   - 899 instances of repeated punctuation
   - Confirmed FP16 precision as primary culprit

4. **Phase B Finetuning Pipeline** (NEW)
   - MS-MARCO subset preparation and LoRA training plan
   - Reproducible finetuning workflow for Table 3

5. **Systematic Methodology Documentation** (NEW)
   - PHASE_A_COMPLETE.md: All configuration details
   - PAPER_ALIGNMENT.md: Exact methodology matching
   - METHODOLOGY_CHANGES.md: Jan 24 index update
   - Enables future researchers to build on our work

**Visual**:
- Five boxes highlighting novel contributions
- "NEW" badges for each
- GitHub icon pointing to documentation

---

#### Slide 22: Limitations & Future Work

**Title**: What's Next for RAG Reproduction

**Content**:

**Current Limitations**:
1. RAG-Sequence improved with FP16 off, but still below paper
2. Dev sets vs test sets (unavoidable)
3. Resource constraints (full hyperparameter search expensive)
4. Single random seed (42) - no variance analysis
5. Phase B finetuning results pending

**Future Work**:

**Short-term** (1-2 weeks):
- Complete Phase B finetuning (MS-MARCO)
- Finish CuratedTrec evaluation
- Complete generation parameter grid search
- Add statistical significance tests
- Cross-encoder reranking experiment

**Medium-term** (1-2 months):
- End-to-end retriever training (rag-end2end-retriever/)
- Custom knowledge dataset experiments
- Multi-seed evaluation for variance
- Explore other RAG variants (RAG-Sequence-Light)

**Long-term** (research directions):
- Domain-specific RAG (medical, legal, scientific)
- Multilingual RAG
- Smaller, faster RAG models
- Improved fusion methods

**Visual**:
- Timeline showing short/medium/long term
- Icons for each work item
- "Open questions" callout

---

#### Slide 23: Impact & Takeaways

**Title**: Why This Project Matters

**Content**:

**For Reproducibility Science**:
- Demonstrates challenges even with official implementations
- Shows value of systematic bug hunting
- Provides methodology for others to follow

**For RAG Research**:
- Identifies specific implementation pitfalls
- Quantifies failure modes for improvement
- Extends evaluation beyond paper's scope

**For Practical Applications**:
- RAG is powerful but implementation-sensitive
- Proper evaluation (retrieval + generation) is critical
- Ablation studies guide deployment decisions

**Personal Learning**:
- Large-scale NLP engineering (21M passages)
- Cloud computing for research (Modal)
- Scientific debugging and analysis
- Reproducibility best practices

**Visual**:
- Four impact areas with icons
- "Key takeaway" callout boxes
- Personal reflection section

---

#### Slide 24: Thank You & Questions

**Title**: Thank You

**Content**:

**Project Resources**:
- 📊 Full Results: `/results/phase_a/`
- 📝 Documentation: `PHASE_A_COMPLETE.md`, `PAPER_ALIGNMENT.md`
- 💻 Code: GitHub [repository link]
- 📧 Contact: [your email]

**Acknowledgments**:
- Paper authors: Lewis et al., 2020
- HuggingFace Transformers team
- Modal platform for cloud compute
- [Course instructors/TAs]

**Questions?**

**Visual**:
- Large "Thank You" text
- QR code to GitHub repo
- Contact information
- Clean, simple design

---

### BACKUP SLIDES (Not in main presentation, for Q&A)

---

#### Backup 1: Technical Details - FAISS Index

**Title**: Deep Dive: FAISS Index Configuration

**Content**:

**Index Type**: IVF+PQ (Inverted File Index with Product Quantization)

**Specifications**:
- 21M vectors (768 dimensions each)
- IVF: 4096 clusters (√21M ≈ 4583, rounded to power of 2)
- PQ: 64 subquantizers, 8 bits each
- Compressed size: ~36GB (vs ~60GB uncompressed)

**Trade-offs**:
- Recall: ~99% (vs 100% for exact search)
- Speed: 100-1000× faster than exact search
- Memory: 40% reduction vs exact

**Why This Matters**:
- Enables running on single GPU (A100 40GB)
- Matches paper's configuration exactly
- Previous HNSW build was incorrect

**Visual**:
- Diagram of IVF+PQ structure
- Comparison table (exact vs compressed)
- Memory/speed trade-off curve

---

#### Backup 2: Technical Details - Generation Process

**Title**: Deep Dive: RAG Generation Marginalization

**Content**:

**RAG-Sequence Marginalization**:
```
p(y|x) = Σ_z p(y|x,z) p(z|x)
```
- Retrieves k documents: z₁, z₂, ..., z_k
- Computes probability of answer y given each document
- Sums over all k documents (weighted by retrieval score)
- Single document selection per sequence

**RAG-Token Marginalization**:
```
p(y|x) = Π_i Σ_z p(y_i|x,z,y₁...y_{i-1}) p(z|x)
```
- For each token position i:
  - Computes probability given each of k documents
  - Marginalizes over documents
- Different documents can influence different tokens

**Computational Complexity**:
- RAG-Sequence: O(k × L) where L is sequence length
- RAG-Token: O(k × L²) more expensive

**Visual**:
- Mathematical formulas
- Computational graph diagrams
- Complexity comparison

---

#### Backup 3: Cost Analysis

**Title**: Modal Cloud Computing Costs

**Content**:

**Phase A Costs** (8 evaluations):
- RAG-Sequence × 3 datasets: 3 × $1.50 = $4.50
- RAG-Token × 3 datasets: 3 × $2.00 = $6.00
- Setup & testing: ~$2.50
- **Total Phase A**: ~$13.00

**Ablation Study Estimated Costs**:
- K-value ablation: 5 runs × $0.80 = $4.00
- Generation params: 3 runs × $2.50 = $7.50
- CuratedTrec: 2 runs × $1.00 = $2.00
- FP16 diagnostic: 1 run × $1.50 = $1.50
- **Total Ablations**: ~$15.00

**Total Project Cost**: $13 + $15 = **~$28.00**

**Cost per evaluation**:
- Retrieval-only: ~$0.50 (15-20 min)
- E2E full: ~$1.50-2.00 (30-35 min)
- E2E subset (10 files): ~$0.30 (8-10 min)

**Visual**:
- Pie chart of cost breakdown
- Table of individual run costs
- Comparison to alternatives (local: impossible, AWS: ~2× cost)

---

#### Backup 4: Dataset Characteristics

**Title**: Understanding the QA Benchmarks

**Content**:

**Natural Questions (NQ)**:
- Source: Real Google search queries
- Answer type: Short factoid answers
- Difficulty: Medium
- Example: "who painted the mona lisa" → "Leonardo da Vinci"

**TriviaQA**:
- Source: Trivia enthusiast websites
- Answer type: Factoid, often requires inference
- Difficulty: Hard (designed for trivia experts)
- Example: "Which king was married to Eleanor of Aquitaine?" → "Henry II"

**WebQuestions**:
- Source: Google Suggest API
- Answer type: Freebase entity IDs (converted to text)
- Difficulty: Medium-Hard
- Example: "where is the capital of brazil" → "Brasília"

**CuratedTrec**:
- Source: TREC QA Track, manually curated
- Answer type: Short factoid answers
- Difficulty: Medium
- Example: "Who is the author of the book '1984'?" → "George Orwell"

**Visual**:
- Table comparing 4 datasets
- Example questions from each
- Difficulty ratings

---

#### Backup 5: Related Work Comparison

**Title**: RAG vs Other Knowledge-Intensive Models

**Content**:

**Closed-Book Models** (parametric only):
- T5: 34.5% on NQ (11B params)
- GPT-3: 29.9% on NQ (175B params)
- Limitation: Knowledge in parameters only

**Retrieval-Based Models**:
- DPR: 41.5% on NQ (retrieval + extractive QA)
- RAG: 44.5% on NQ (retrieval + generative QA)
- Advantage: External knowledge, updatable

**Hybrid Models** (recent):
- Atlas (2022): 64.0% on NQ (with better retriever)
- RETRO (2022): Scales to 7B params
- RAG-2 (2023): Multi-hop retrieval

**Our Contribution**:
- Systematic reproduction of foundational RAG paper
- Ablation studies not in original work
- Bug identification in implementation

**Visual**:
- Timeline of models (2020-2023)
- Performance comparison chart
- Architecture comparison diagram

---

## Presentation Delivery Notes

### Time Allocation
- Intro: 3-4 min (Slides 1-4)
- Methodology: 4-5 min (Slides 5-8)
- Root Cause: 5-6 min (Slides 9-13)
- Extensions: 4-5 min (Slides 14-19)
- Phase B: 3-4 min (Slides 19b-19c)
- Conclusions: 2-3 min (Slides 20-24)
- Q&A: 3-5 min (with backup slides)

### Key Messages to Emphasize
1. **Reproducibility is challenging** even with official code
2. **Systematic evaluation** reveals hidden issues
3. **Ablation studies** provide actionable insights
4. **Documentation** is critical for future work

### Potential Questions to Prepare For
1. "Why didn't you fix the RAG-Sequence bug?"
2. "How do you know it's not the retrieval?"
3. "What's the practical impact of your k-value findings?"
4. "How much did this cost?"
5. "What would you do differently?"
6. "Can you explain RAG-Sequence vs RAG-Token mathematically?"

### Visual Design Recommendations
- **Consistent color scheme**: Blue (RAG-Token), Red (RAG-Sequence), Green (correct), Red (error)
- **Icons**: Use consistently (retrieval=magnifying glass, generation=text, bug=warning)
- **Fonts**: Large enough to read (min 18pt for body text)
- **Charts**: Simple, labeled, with legends
- **Code**: Syntax highlighting, keep snippets short (<10 lines)

### Transitions
- Use transition phrases to connect sections
- Example: "Now that we've seen the reproduction results, let's investigate why performance is low..."
- Example: "Having identified the bug, we can now focus our extensions on the working model..."

---

## Files to Generate Before Presentation

**Visualizations** (from extensions/tools/plot_results.py):
1. table1_comparison.png
2. table1_delta.png
3. k_ablation.png (after experiments)
4. generation_heatmap.png (after experiments)
5. failure_breakdown.png (after analysis)
6. model_variant_comparison.png

**Data Files**:
1. table1_results.json (✅ exists)
2. k_ablation_results.json (after experiments)
3. generation_ablation_results.json (after experiments)
4. failure_analysis.json (after analysis)
5. msmarco_comparison.json (after Phase B)

**Documentation**:
1. PHASE_1_DIAGNOSTICS.md (✅ created)
2. RESULTS_ANALYSIS.md (after ablations)
3. results_summary.md (after ablations)
4. PHASE_B_RESULTS.md (after Phase B)

---

## Presentation Assembly Checklist

**Before creating slides**:
- [ ] Complete Phase 1 diagnostics (✅ done)
- [ ] FP16 fix attempt (✅ done)
- [ ] Run k-value ablation (pending)
- [ ] Run generation parameter ablation (pending)
- [ ] Complete failure mode analysis (pending)
- [ ] Run CuratedTrec evaluations (pending)
- [ ] Run Phase B finetuning (MS-MARCO) (pending)
- [ ] Evaluate baseline vs finetuned on MS-MARCO (pending)

**Slide creation**:
- [ ] Extract figures from paper (architecture diagram, formulas)
- [ ] Generate all visualizations from code
- [ ] Create custom graphics (icons, flowcharts)
- [ ] Format tables consistently
- [ ] Add animations where helpful (reveal bullet points)

**Practice & Polish**:
- [ ] Time each section (adjust content if needed)
- [ ] Practice transitions between slides
- [ ] Prepare answers to likely questions
- [ ] Test backup slides (can navigate quickly)
- [ ] Export as PDF backup (in case of software issues)

---

## Next Steps

**Immediate** (after decision on FP16 fix):
1. If fixing: Run extensions/modal/modal_rag_eval.py with use_fp16=false
2. If not fixing: Proceed to k-value ablation

**This week**:
1. Complete ablation experiments
2. Generate all visualizations
3. Fill in [PLACEHOLDER] sections above

**Next week**:
1. Create PowerPoint slides from this content
2. Practice presentation
3. Prepare Q&A responses

**Status**: Content structure complete, awaiting experimental results
