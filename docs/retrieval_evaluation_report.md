# FinBase Phase 3 — Retrieval Evaluation Report

**Dataset:** `finbase_retrieval_eval_v1` (`v1.0.0`, 48 queries)
**Generated (UTC):** `2026-12-27T04:48:18.989086+00:00`
**Embedding Model:** `BAAI/bge-small-en-v1.5`
**Fusion Parameters:** `rrf_k=60`, `dense_top_k=20`, `bm25_top_k=20`, `eval_top_k=10`
**Reranking Enabled:** `False`

## 1. Dataset Methodology

All queries in `data/evaluation/retrieval_eval_dataset.json` are mapped directly to verified canonical `clause_id` records in `data/structured/finbase_policies.db` and verified missing TOC sections from Phase 2.1. Graded relevance labels are used for `nDCG@5` (`2` = primary policy rule/table/SLA row directly answering the query; `1` = directly supporting FAQ or corroborating clause).

| Category | Query Count | Focus |
|---|---:|---|
| `conditional_policy` | 6 | Time windows, tier conditions, metro vs non-metro rules, and prerequisites |
| `cross_document` | 3 | Queries spanning 2-3 FinBase policy documents simultaneously |
| `exact_keyword` | 6 | Exact NPCI codes, policy rule codes, ratios, and statutory form terms |
| `missing_section` | 4 | Queries targeting TOC-listed sections absent from source PDFs |
| `natural_language` | 8 | Standard customer support questions phrased naturally |
| `numerical_financial` | 6 | Slabs, fees, APRs, caps, GST, and tiered thresholds |
| `paraphrased` | 6 | Colloquial wording testing semantic matching beyond exact tokens |
| `policy_conflict` | 6 | All 6 Phase 2.1 unresolved policy contradictions |
| `quarantined_value` | 3 | Corrupted source numerals (`I5,00,0`, `I1,00,0`) flagged as uncertain |

## 2. Evaluation Metric Definitions

- **Recall@5 / Recall@10:** Fraction of a query's labeled relevant clauses present in the top-5 / top-10 unique retrieved results.
- **Precision@5:** Fraction of the 5 top-ranked slots occupied by relevant clauses (`hits_in_top_5 / 5`). Note: queries with fewer than 5 labeled relevant clauses have a theoretical Precision@5 ceiling below 1.0 (e.g., 1 relevant clause caps Precision@5 at 0.2000).
- **MRR (Mean Reciprocal Rank):** Mean across queries of `1 / rank` of the first relevant clause found within the top 10 (`0.0` if none in top 10).
- **nDCG@5:** Normalized Discounted Cumulative Gain at rank 5 using exponential gains `(2^rel - 1) / log2(rank + 1)` over graded relevance labels (`2` vs `1`).

## 3. Overall Comparison: Dense vs BM25 vs Hybrid RRF

| Method | Queries | Recall@5 | Recall@10 | Precision@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| Dense (`BAAI/bge-small-en-v1.5`) | 48 | 0.7848 | 0.8738 | 0.5167 | 0.9132 | 0.7498 |
| BM25 (financial tokenizer) | 48 | 0.7179 | 0.8458 | 0.4667 | 0.9243 | 0.6776 |
| Hybrid RRF (`k=60`) | 48 | 0.7735 | 0.8887 | 0.5042 | 0.9184 | 0.7258 |

## 4. Category-Level Results

| Category | n | Dense R@5 | BM25 R@5 | Hybrid R@5 | Dense R@10 | BM25 R@10 | Hybrid R@10 | Dense MRR | BM25 MRR | Hybrid MRR | Hybrid nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `conditional_policy` | 6 | 0.6667 | 0.7222 | 0.6333 | 0.8333 | 0.7833 | 0.8333 | 0.9167 | 1.0000 | 1.0000 | 0.5819 |
| `cross_document` | 3 | 0.7667 | 0.5889 | 0.7000 | 0.8333 | 0.9333 | 0.8333 | 1.0000 | 0.6111 | 1.0000 | 0.7459 |
| `exact_keyword` | 6 | 0.7778 | 0.8333 | 0.7778 | 0.7778 | 0.8333 | 0.8333 | 0.9167 | 1.0000 | 1.0000 | 0.8245 |
| `missing_section` | 4 | 0.4583 | 0.3833 | 0.3750 | 0.6667 | 0.5833 | 0.6667 | 0.6250 | 0.5500 | 0.5625 | 0.3747 |
| `natural_language` | 8 | 0.7778 | 0.7243 | 0.8016 | 0.9115 | 0.8686 | 0.9531 | 0.9167 | 1.0000 | 0.8750 | 0.6601 |
| `numerical_financial` | 6 | 0.7917 | 0.6611 | 0.8250 | 0.8583 | 0.8583 | 0.9333 | 1.0000 | 0.8889 | 0.8889 | 0.7498 |
| `paraphrased` | 6 | 0.9444 | 0.7056 | 0.9111 | 0.9444 | 0.8778 | 0.9444 | 0.9167 | 1.0000 | 1.0000 | 0.8212 |
| `policy_conflict` | 6 | 0.8722 | 0.8056 | 0.8722 | 1.0000 | 0.9000 | 0.9333 | 1.0000 | 1.0000 | 1.0000 | 0.8875 |
| `quarantined_value` | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 1.0000 | 0.8333 | 0.8770 |

## 5. Policy-Aware Safety Validation (Validated Hybrid Pipeline)

| Safety Check | Passed / Total | Denominator Meaning | Rate |
|---|---:|---|---:|
| Unique Unresolved Conflicts Surfaced | 6 / 6 | 6 unique unresolved conflicts in SQLite | 1.0000 |
| Conflict-Applicable Query Checks | 7 / 7 | 6 `policy_conflict` queries + `EVAL-009` (`CONF-PAY-SLA-001`) | 1.0000 |
| Quarantined Financial Value Queries | 4 / 4 | 4 queries touching 2 unique corrupted numerals (`I5,00,0`, `I1,00,0`) | 1.0000 |
| All Uncertainty-Labeled Queries | 6 / 6 | 4 corrupted-numeral queries + 2 uncertain-table queries (`EVAL-006`, `EVAL-036`) | 1.0000 |
| Missing TOC Section Warnings Emitted | 5 / 5 | 4 `missing_section` queries + `EVAL-031` (`KYC::21`) | 1.0000 |

## 6. Failure and Partial-Recall Cases (Hybrid RRF)

Queries where Hybrid RRF had `Recall@10 < 1.0` or `MRR < 0.5`:

| Query ID | Category | R@5 | R@10 | MRR | Query Text |
|---|---|---:|---:|---:|---|
| `EVAL-002` | `exact_keyword` | 0.5000 | 0.5000 | 1.0000 | FOIR threshold Fixed Obligation to Income Ratio personal loan |
| `EVAL-003` | `exact_keyword` | 0.5000 | 0.5000 | 1.0000 | CC-SEC-404 credit card daily ATM cash withdrawal cap |
| `EVAL-011` | `natural_language` | 0.3750 | 0.6250 | 0.5000 | Compare the annual membership fees and foreign currency markup for FinBase Neo, Luxe, and Metal credit cards. |
| `EVAL-015` | `paraphrased` | 0.6667 | 0.6667 | 1.0000 | If I close my fixed deposit after five days, will I get any interest? |
| `EVAL-022` | `numerical_financial` | 0.4000 | 0.6000 | 0.3333 | What is the Minimum Amount Due formula and monthly APR interest rate on FinBase credit cards? |
| `EVAL-029` | `conditional_policy` | 0.4000 | 0.6000 | 1.0000 | How much part-prepayment on a personal loan is penalty-free and when is it allowed? |
| `EVAL-030` | `conditional_policy` | 0.4000 | 0.4000 | 1.0000 | What are the income and work experience requirements for salaried vs self-employed personal loan applicants? |
| `EVAL-035` | `policy_conflict` | 0.6000 | 0.6000 | 1.0000 | What is the fee and GST for savings account ATM withdrawals beyond the free monthly limit? |
| `EVAL-042` | `missing_section` | 0.3333 | 0.6667 | 1.0000 | Show the complete Reward Points Accrual and Redemption Matrix from the credit card policy. |
| `EVAL-044` | `missing_section` | 0.0000 | 0.0000 | 0.0000 | Provide the Master Fixed Deposit Interest Rate Matrix table. |
| `EVAL-045` | `missing_section` | 0.5000 | 1.0000 | 0.2500 | Where is the Dispute Arbitration and Chargeback Workflow section in the Payments SOP? |
| `EVAL-048` | `cross_document` | 0.5000 | 0.5000 | 1.0000 | Compare contactless payment limits on FinBase credit cards versus savings debit cards. |

## 7. Honest Interpretation

- **Overall ranking comparison:** Hybrid RRF achieved `Recall@5=0.7735`, `Recall@10=0.8887`, `MRR=0.9184`, and `nDCG@5=0.7258`, compared with Dense (`R@5=0.7848`, `R@10=0.8738`, `MRR=0.9132`, `nDCG@5=0.7498`) and BM25 (`R@5=0.7179`, `R@10=0.8458`, `MRR=0.9243`, `nDCG@5=0.6776`).
- **Where differences occur:** Exact policy/error identifiers (e.g., `U69`, `SAV-OPS-401`, `CC-SEC-404`, `FOIR`) benefit from BM25 token preservation, whereas paraphrased and natural-language queries benefit from semantic matching in `BAAI/bge-small-en-v1.5`. Repeated boilerplate/near-duplicate operational FAQ entries (`case 1..100` differing only by case index) compete for top-5 slots in some categories, reducing `Precision@5` and `Recall@5` when multiple distinct clauses are labeled.
- **Safety guarantees:** Conflict surfacing, quarantined value uncertainty flagging, and missing TOC section warnings operate deterministically on top of retrieved evidence via SQLite metadata without altering raw rankings or guessing missing values.
