# Ablation Studies vs Phase B - Decision Guide

## TL;DR Comparison

| Aspect | **Ablation Studies** | **Phase B (Original Plan)** |
|--------|---------------------|----------------------------|
| **Goal** | Understand what makes RAG work | Show RAG can be adapted to new tasks |
| **Focus** | Pre-trained models (Table 1) | Finetuning RAG (Table 3/4) |
| **Cost** | ~$15-20 | ~$3-5 |
| **Time** | 1-2 weeks | 3-5 days |
| **Novelty** | Some novel analyses | Reproducing paper Tables 3-4 |
| **Paper alignment** | Extension beyond paper | Reproducing paper results |

---

## What is Phase B?

**Phase B** was the original plan to reproduce **Tables 3 and 4** from the RAG paper:

### Table 3: MS-MARCO (Question Answering)
- **Task**: Answer questions from MS-MARCO dataset
- **Method**: LoRA finetuning of RAG generator on 5K samples
- **Goal**: Show RAG can be adapted to domain-specific QA
- **Cost**: ~$1-2 (T4 GPU, 1-2 hours)

### Table 4: FEVER (Fact Verification)
- **Task**: Classify statements as SUPPORTS/REFUTES/NOT ENOUGH INFO
- **Method**: Finetune RAG on FEVER dataset
- **Goal**: Show RAG can do classification, not just generation
- **Cost**: ~$1-2 (T4 GPU, 1-2 hours)

**Total Phase B**: ~$3-5, reproduces 2 more tables from paper

---

## What Are Ablation Studies?

**Ablation studies** systematically modify components to understand their contribution.

### Proposed Ablations (from my plan):

#### 1. K-Value Ablation (~$4, 3-4 hours)
- **Question**: How many documents should RAG retrieve?
- **Method**: Test k ∈ {1, 3, 5, 10, 20}
- **Insight**: Find optimal retrieval depth
- **Novel**: Paper doesn't systematically explore this
- **Practical value**: High (helps deployment decisions)

#### 2. Generation Parameter Ablation (~$8, 6-8 hours)
- **Question**: What generation settings maximize EM?
- **Method**: Grid search over num_beams, min_length
- **Insight**: Optimize answer quality
- **Novel**: Paper doesn't explore this systematically
- **Practical value**: Medium (could improve baseline scores)

#### 3. Failure Mode Analysis (~$0, 4-6 hours)
- **Question**: Where does RAG fail? Retrieval or generation?
- **Method**: Classify errors by type
- **Insight**: Guide future improvements
- **Novel**: Yes (not in paper)
- **Practical value**: High (identifies bottlenecks)

#### 4. Complete Dataset Coverage (~$2, 2 hours)
- **Question**: How does RAG perform on CuratedTrec?
- **Method**: Run missing evaluation
- **Insight**: Complete Table 1 reproduction
- **Novel**: No (just completing Table 1)
- **Practical value**: Medium (completeness)

---

## Phase B: Detailed Breakdown

### Task 1: MS-MARCO Finetuning

**What it reproduces**: RAG paper Table 3
- Paper shows: RAG-Token achieves X% on MS-MARCO after finetuning
- We would: Finetune on 5K sample subset, evaluate on dev set

**Implementation**:
```bash
# 1. Prepare MS-MARCO subset (free, local, ~30 min)
python extensions/tools/prepare_msmarco_subset.py \
    --train-path extensions/data/msmarco_train.json \
    --output-dir extensions/data/msmarco_subset \
    --train-samples 5000

# 2. Upload to Modal
modal run extensions/modal/modal_lora_finetune.py::upload_training_data

# 3. Finetune with LoRA (~$1-2, 60-90 min)
modal run extensions/modal/modal_lora_finetune.py::finetune_rag_lora \
    --data-dir /extensions/data/msmarco_subset \
    --epochs 1 \
    --lora-rank 16

# 4. Evaluate finetuned model (~$1, 30 min)
modal run extensions/modal/modal_rag_eval.py::evaluate_finetuned \
    --checkpoint /checkpoints/rag-lora-msmarco \
    --dataset msmarco-dev
```

**What you learn**:
- Can RAG be adapted to new QA domains?
- How much does finetuning improve over pre-trained?
- Is LoRA sufficient or do we need full finetuning?

**Value**:
- ✅ Reproduces paper Table 3
- ✅ Shows RAG flexibility
- ❌ Not very novel (just following paper)

---

### Task 2: FEVER Fact Verification

**What it reproduces**: RAG paper Table 4
- Paper shows: RAG can do classification (SUPPORTS/REFUTES/NEI)
- We would: Finetune RAG as classifier, evaluate accuracy

**Implementation**:
```bash
# 1. Download FEVER data (free, ~5 min)
./extensions/local/download/download_fever.sh

# 2. Finetune for classification (~$1-2, 60-90 min)
modal run extensions/modal/modal_lora_finetune.py::finetune_rag_lora \
    --data-dir /data/fever \
    --task classification \
    --num-labels 3

# 3. Evaluate (~$1, 30 min)
modal run extensions/modal/modal_rag_eval.py::evaluate_fever \
    --checkpoint /checkpoints/rag-lora-fever
```

**What you learn**:
- Can RAG do classification (not just generation)?
- How does retrieval help fact verification?
- How does it compare to BERT-based classifiers?

**Value**:
- ✅ Reproduces paper Table 4
- ✅ Shows RAG versatility beyond QA
- ❌ Not novel (following paper)

---

## Decision Matrix

### Choose **Ablation Studies** if:

✅ You want to **understand** how RAG works
✅ You want **novel insights** not in the paper
✅ You want to **explain performance gaps**
✅ You value **deep analysis** over breadth
✅ You're okay with longer timeline (1-2 weeks)
✅ Presentation will focus on **critical thinking**

**Best for**: Research-oriented project, demonstrating analysis skills

---

### Choose **Phase B** if:

✅ You want to **reproduce more of the paper** (Tables 3-4)
✅ You want to show **RAG flexibility** (finetuning, classification)
✅ You prefer **faster completion** (3-5 days)
✅ You want **lower cost** (~$3-5 vs ~$15-20)
✅ You want **breadth** (more tasks) over depth
✅ Presentation will focus on **comprehensive reproduction**

**Best for**: Completeness-oriented project, showing implementation skills

---

## Hybrid Option: Phase B + Selected Ablations

**What**: Do Phase B + 1-2 quick ablations

**Timeline**: 1 week
**Cost**: ~$8-12

**Example combination**:
1. **Phase B** (~$3-5, 3 days)
   - MS-MARCO finetuning
   - FEVER classification
   - Reproduces Tables 3-4

2. **K-Value Ablation** (~$4, 1 day)
   - Quick, high-impact
   - Novel insight
   - Demonstrates analysis

3. **Failure Mode Analysis** (~$0, 1 day)
   - Free (uses existing results)
   - Deep insight
   - Shows critical thinking

**Presentation structure**:
- Section 1: Table 1 reproduction (Phase A - done)
- Section 2: Tables 3-4 reproduction (Phase B - finetuning)
- Section 3: Extensions (k-value + failure analysis)
- Section 4: Lessons learned

**Value**: Best of both worlds - breadth + some depth

---

## My Recommendation

Given your context:
- ✅ Tight 1-2 week timeline
- ✅ Cost-conscious ($3-5 better than $15-20)
- ✅ Want "desirable" work (you mentioned Phase B is more desirable)

**I recommend: Hybrid Option (Phase B + 2 quick ablations)**

**Rationale**:
1. **Phase B** aligns with your original plan and shows RAG versatility
2. **K-value ablation** adds novel contribution (paper doesn't do this)
3. **Failure mode analysis** is FREE and demonstrates deep thinking
4. **Total cost**: ~$8-12 (vs ~$18-20 for full ablations)
5. **Timeline**: ~1 week (feasible)
6. **Presentation**: Strong narrative (reproduction + novel insights)

---

## Implementation Plan: Hybrid Approach

### Week 1: Phase B Foundation (Days 1-4)

**Day 1 (Today)**: FP16 diagnostic + MS-MARCO prep
- Run FP16 test (you're doing this now)
- Download MS-MARCO data (~30 min)
- Prepare 5K subset (~30 min)
- Cost: $1.50 (FP16 test)

**Day 2**: MS-MARCO finetuning
- Upload data to Modal (~5 min)
- Run LoRA finetuning (~90 min)
- Evaluate finetuned model (~30 min)
- Cost: ~$2-3

**Day 3**: FEVER classification
- Download FEVER data (~5 min)
- Finetune for classification (~90 min)
- Evaluate (~30 min)
- Cost: ~$2-3

**Day 4**: Analysis day (FREE)
- Parse all results
- Generate comparison tables
- Start failure mode analysis

**Phase B deliverables**:
- ✅ Table 3: MS-MARCO results
- ✅ Table 4: FEVER results
- ✅ Before/after finetuning comparison
- **Cost**: ~$4-6

---

### Week 1: Quick Ablations (Days 5-7)

**Day 5**: K-value ablation
- Run k ∈ {1, 5, 10, 20} on NQ (parallel)
- Analyze results
- Generate visualization
- Cost: ~$3-4

**Day 6**: Failure mode analysis (FREE)
- Extend extensions/modal/modal_rag_eval.py to track error types
- Classify retrieval vs generation failures
- Generate breakdown visualization
- Find patterns in failures
- Cost: $0

**Day 7**: Buffer + documentation
- Clean up results
- Write analysis sections
- Prepare figures for presentation
- Cost: $0

**Ablation deliverables**:
- ✅ K-value optimization chart
- ✅ Failure breakdown pie chart
- ✅ Error pattern analysis
- **Cost**: ~$3-4

---

### Week 2: Presentation (Days 8-14)

**Days 8-10**: Create slides
- Use PRESENTATION_CONTENT.md as template
- Fill in Phase B results
- Add ablation findings
- Create all visualizations

**Days 11-12**: Practice & polish
- Time sections
- Prepare Q&A responses
- Create backup slides

**Days 13-14**: Final review & delivery

---

## Total Cost Comparison

| Approach | Phase A | Diagnostics | Main Work | Total |
|----------|---------|-------------|-----------|-------|
| **Full Ablations** | $13 | $1.50 | $18-20 | **$32-35** |
| **Phase B Only** | $13 | $1.50 | $3-5 | **$17-20** |
| **Hybrid** | $13 | $1.50 | $7-10 | **$21-25** |

---

## Phase B vs Paper Tables

For context, here's what tables Phase B would reproduce:

**Already done (Phase A)**:
- ✅ **Table 1**: Open-domain QA (NQ, TriviaQA, WebQ, CuratedTrec)

**Phase B would add**:
- 📝 **Table 3**: MS-MARCO NLG (generation quality on MS-MARCO)
- 📝 **Table 4**: FEVER (3-way classification accuracy)

**Still missing** (out of scope):
- ❌ **Table 2**: Jeopardy! (would need special dataset)
- ❌ **Figure 3**: Ablation studies (but we'd add our own!)
- ❌ **Table 5**: Entity linking (different task type)

---

## Questions to Help You Decide

1. **What matters more for your grade?**
   - Reproducing paper completely → Phase B
   - Demonstrating critical analysis → Ablations
   - Both → Hybrid

2. **What's your comfort level with costs?**
   - Must minimize ($<20) → Phase B only
   - Can spend moderately ($20-25) → Hybrid
   - Can spend freely ($30-35) → Full ablations

3. **What's your presentation goal?**
   - "I reproduced Tables 1, 3, 4 from the paper" → Phase B
   - "I found RAG-Sequence bug and optimized k-value" → Ablations
   - "I reproduced Tables 1, 3, 4 AND found novel insights" → Hybrid

4. **How much time do you realistically have?**
   - 3-5 days → Phase B only
   - 7-10 days → Hybrid
   - 10-14 days → Full ablations

---

## Next Steps

**After FP16 test completes**, tell me:

1. **Your choice**: Phase B only, Hybrid, or Full Ablations?
2. **Your constraints**: Time available, budget limit, presentation focus
3. **FP16 results**: Did it fix RAG-Sequence?

Then I'll create a detailed execution plan with exact commands and timeline.

**My guess**: You'll prefer **Hybrid** based on:
- Original preference for Phase B
- 1-2 week timeline
- Cost consciousness
- Desire for completeness + some novelty

But I'll wait for your input! 🎯
