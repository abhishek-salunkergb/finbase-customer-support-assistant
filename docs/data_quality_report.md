# FinBase Knowledge Base — Data Quality Report (Phase 2 Audit)

- **Pipeline Version:** `0.2.0`
- **Documents Audited:** 6 / 6 expected
- **Total Issues Logged:** 189

## 1. Non-Fabrication & Financial Data Integrity Policy

1. **No Silent Repairs:** Uncertain or corrupted financial values (`I5,00,0`, `I1,00,0`) are never auto-corrected by heuristics.
2. **Preserve Conflicts:** Contradictory SLA, fee, waiver, and scope statements are preserved with `conflict_ids` and `quality_status="conflicted"`.
3. **Full Provenance:** Every section, table, clause, and quality issue links back to `source_document_id`, `original_filename`, `document_code`, `section_number`, and exact `page_numbers`.

---

## 2. Executive Defect Summary

| Defect Category | Count | Severity | Status |
|---|---:|---|---|
| Missing TOC Sections | 6 | High | Unresolved (abstain on missing coverage) |
| Policy Conflicts & Cross-Ref Mismatches | 6 | High / Warning | Unresolved (disclose both sources) |
| Corrupted / Ambiguous Numerals | 2 | Critical | Quarantined (`amount=None`, `is_uncertain=True`) |
| Corrupted INR Glyph (`'I'` -> `'₹'`) | 6 docs | Warning | Context-normalized (`raw_text` preserved) |
| Table Validation Warnings (Continuations / Corrupted Cells) | 23 | Warning / High | Preserved with `validation_status` |
| Orphaned / Flattened Table Fragments | 3 | Warning | Flagged for manual inspection |
| Exact Duplicate Groups | 12 | Info | Linked to canonical IDs |
| Near-Duplicate Groups (Templated Sections & FAQs) | 125 | Info | Linked to canonical IDs |

---

## 3. Missing Sections Listed in Tables of Contents

| Filename | Document Code | Missing Section | TOC Title |
|---|---|---|---|
| `sample_1.pdf` | `FB-POL-FDW-2026-V3` | Section 21 | Master Fixed Deposit Interest Rate Matrix |
| `sample_2.pdf` | `FB-SOP-PAY-2026-V4` | Section 22 | Dispute Arbitration and Chargeback Workflow |
| `sample_3.pdf` | `FB-POL-CC-2026-V5` | Section 22 | Reward Points Accrual and Redemption Matrix |
| `sample_4.pdf` | `FB-POL-SAV-2026-V3` | Section 22 | Electronic Fund Transfer Limits and Cutoff Times |
| `sample_6.pdf` | `FB-POL-KYC-SEC-2026-V5` | Section 21 | Zero Liability Fraud Policy & Reporting Timelines |
| `sample_6.pdf` | `FB-POL-KYC-SEC-2026-V5` | Section 22 | Video KYC Operating Standards & Technical Prerequisites |

---

## 4. Conflicting Policy Values & Cross-Reference Discrepancies

### ISS-CONFLICT-PAY-SLA: Payment auto-reversal & delayed compensation SLA discrepancy
- **Document:** `sample_2.pdf` (`FB-SOP-PAY-2026-V4`)
- **Pages:** [1, 8] | **Sections:** `2 vs 21`
- **Details:** Section 2 (and FAQ Q002) state a universal T+2 business-day reversal SLA with ₹100/day compensation beyond T+2 business days. Section 21 Master Matrix instead lists P2P UPI Regulatory SLA as T+1 Day vs FinBase Standard SLA T+2 Business Days, IMPS compensation beyond T+1, and P2M/ATM/POS compensation only beyond T+5 (even where FinBase Standard SLA is T+2 or T+3 Business Days).
  - Evidence (Section 2, p. 1): `• If the reversal takes longer than T+2 business days, FinBase compensates the customer I100 per calendar day of delay.`
  - Evidence (Section 21, p. 8): `Transaction Scenario: P2P UPI Failed Debit | Regulatory SLA: T + 1 Day | FinBase Standard SLA: T + 2 Business Days | Customer Compensation if Delayed: I100 per day beyond T+2`
  - Evidence (Section 21, p. 8): `Transaction Scenario: P2M Merchant Online Debit Failed | Regulatory SLA: T + 5 Days | FinBase Standard SLA: T + 2 Business Days | Customer Compensation if Delayed: I100 per day beyond T+5`

### ISS-CONFLICT-CC-WAIVER-PERIOD: Credit card annual fee waiver period discrepancy (membership year vs calendar year)
- **Document:** `sample_3.pdf` (`FB-POL-CC-2026-V5`)
- **Pages:** [2, 10, 11, 13, 15, 16, 18, 20, 21, 23, 25] | **Sections:** `1.2 vs 23`
- **Details:** Section 1.2 (page 2) specifies that the FinBase Luxe annual fee is waived if spend exceeds ₹1,20,000 in the 'preceding membership year', whereas Cardholder FAQ entries (10 occurrences, starting page 10) cite Section 1.2 as 'previous calendar year'.
  - Evidence (Section 1.2, p. 2): `• Annual Fee Waiver: The annual fee for subsequent years is 100% waived if the total annual card spend exceeds I1,20,000 in the preceding membership year.`
  - Evidence (FAQ (CC-RULE-002), p. 10): `Q002: What is the annual fee for the FinBase Luxe card and how can I get it waived? (Card operational case 2) The annual fee is I999 + 18% GST. As per Section 1.2, it is 100% waived if your total annual spends exceed I1,20,000 in the previous calendar year. [R`

### ISS-CONFLICT-SAV-ATM-GST: Savings ATM withdrawal fee GST specification discrepancy
- **Document:** `sample_4.pdf` (`FB-POL-SAV-2026-V3`)
- **Pages:** [2, 8, 9, 11, 13, 14, 16, 18, 19, 21, 23, 24] | **Sections:** `3 vs 21/23`
- **Details:** Section 3 (page 2) explicitly states 'I21 + 18% GST', whereas Section 21 Master Schedule and FAQ entries (12 occurrences) state 'I21 + GST' without specifying the GST percentage.
  - Evidence (Section 3, p. 2): `• Subsequent ATM cash withdrawals beyond the free allowance incur a fee of I21 + 18% GST per transaction.`
  - Evidence (Section 23, p. 9): `Q004: How many free ATM withdrawals are available each month? (Operational inquiry 4) Under Section 3, customers receive 5 free cash withdrawals per month at partner ATMs (3 free per month at other metro ATMs). Subsequent withdrawals cost I21 + GST. [Reference`

### ISS-CONFLICT-PL-MANDATE-FEE: Personal loan mandate registration fee discrepancy (₹150-₹400 vs ₹150-₹350)
- **Document:** `sample_5.pdf` (`FB-POL-PL-2026-V4`)
- **Pages:** [2, 9] | **Sections:** `4.2 vs 21`
- **Details:** Section 4.2 (page 2) specifies e-mandate registration and disbursal stamp duty fees as 'I150 to I400', whereas Section 21 Master Schedule of Charges (page 9) lists Mandate Registration / E-sign as 'I150 - I350 (State Stamp Duty)'.
  - Evidence (Section 4.2, p. 2): `• Disbursal stamp duty and e-mandate registration fees (I150 to I400 depending on state of execution) are borne by the borrower.`
  - Evidence (Section 21, p. 9): `Fee Category: Mandate Registration / E-sign | Standard Charge: I150 - I350 (State Stamp Duty) | Tax Applicability: Included | Waiver Condition: None`

### ISS-CONFLICT-PL-FORECLOSURE-GST: Personal loan foreclosure GST omission and FAQ section cross-reference mismatch
- **Document:** `sample_5.pdf` (`FB-POL-PL-2026-V4`)
- **Pages:** [3, 9, 11, 13, 14, 16, 18, 19, 21, 23, 24] | **Sections:** `6.2 vs 21/23`
- **Details:** Section 6.2 states foreclosure charges (3% < 24 months; 1.5% >= 24 months) without mentioning GST, while Section 21 and FAQ entries add '18% GST Extra'. Additionally, FAQ items for foreclosure and part-prepayment mis-cite 'Section 4.2' and 'Section 4.1' (which cover APR and Processing Fees) instead of Sections 6.2 and 6.1.
  - Evidence (Section 6.2, p. 3): `• The applicable foreclosure charge is 3% of the outstanding principal if the loan is closed prior to completing 24 months of the repayment tenure.`
  - Evidence (Section 21/23, p. 9): `Q001: What is the foreclosure charge if I close my personal loan in 18 months? (Operational case 1) According to FinBase Personal Loan Policy Section 4.2, because the loan is closed prior to completing 24 months, the applicable foreclosure charge is 3% of the `

### ISS-CONFLICT-KYC-2FA-SCOPE: KYC 2FA transaction scope discrepancy (all transactions > ₹2,000 vs outward & card > ₹2,000)
- **Document:** `sample_6.pdf` (`FB-POL-KYC-SEC-2026-V5`)
- **Pages:** [2, 3, 4, 5, 6, 7, 9, 11, 13, 14, 16, 18, 19, 21, 23, 24] | **Sections:** `7-20 vs 23`
- **Details:** Sections 7-20 (Standard *.2, 14 occurrences) state generically '2FA enforcement for transactions above I2,000', whereas FAQ Q010/Q020/... (10 occurrences) attribute to Section 7 a narrower/different scope: 'all outward fund transfers and card transactions exceeding I2,000'.
  - Evidence (Section 7, p. 2): `• Standard 7.2: Two-Factor Authentication (2FA) enforcement for transactions above I2,000.`
  - Evidence (FAQ (SEC-POL-010), p. 9): `Q010: When is Two-Factor Authentication (2FA) mandatory? (Security case 10) Under Section 7, 2FA is mandatory for all outward fund transfers and card transactions exceeding I2,000. [Reference KYC & Security Manual: Clause SEC-POL-010]. • Verification Protocol:`

---

## 5. Corrupted or Uncertain Numerical Values

### ISS-CORRUPT-FB-POL-PL-2026-V4-I1_00_0: Corrupted/uncertain numerical value 'I1,00,0' in FinBase Personal Loans Master Policy & Operational Manual
- **Document:** `sample_5.pdf` (`FB-POL-PL-2026-V4`)
- **Pages:** [9] | **Policy:** Marked uncertain (amount=None); never guess or auto-repair corrupted financial values.
- **Details:** Extracted malformed numeral 'I1,00,0' across topic(s) Loan Cancellation / Reversal Fee (occurrences: 1, pages: [9]). Amount is ambiguous (e.g. missing trailing digit or misplaced comma) and has been marked uncertain.
  - Sample Evidence (p. 9, `None`): `Fee Category: Loan Cancellation / Reversal Fee | Standard Charge: I1,00,0 + Interest accrued during cooling days | Tax Applicability: 18% GST Extra | Waiver Condition: Within 3-day cooling period`

### ISS-CORRUPT-FB-POL-SAV-2026-V3-I5_00_0: Corrupted/uncertain numerical value 'I5,00,0' in FinBase Digital Savings Accounts & Banking Operations Manual
- **Document:** `sample_4.pdf` (`FB-POL-SAV-2026-V3`)
- **Pages:** [2, 3, 4, 5, 6, 7, 8] | **Policy:** Marked uncertain (amount=None); never guess or auto-repair corrupted financial values.
- **Details:** Extracted malformed numeral 'I5,00,0' across topic(s) SAV-OPS-1003, SAV-OPS-1103, SAV-OPS-1203 (occurrences: 17, pages: [2, 3, 4, 5, 6, 7, 8]). Amount is ambiguous (e.g. missing trailing digit or misplaced comma) and has been marked uncertain.
  - Sample Evidence (p. 2, `SAV-OPS-403`): `Standard Code: SAV-OPS-403 | Service Type: Contactless Tap | Daily Limit: I5,00,0 | Monthly Cap: I25,000 | Fee Beyond Limit: Free`

---

## 6. Currency Symbol Extraction Anomaly Note

All six FinBase PDFs exhibited a font/encoding extraction artifact where the Indian Rupee symbol (`₹`) extracted as capital **`I`** (e.g., `I1,000`, `I50,00,000`, `I999`, `I1.2L`, `I21`) rather than `'n'`. Zero `n<digit>` currency corruptions were present in the six supplied PDFs, though the normalizer supports both `'I'` and `'n'` whenever unambiguous currency context is present.

---

## 7. Pages Requiring Manual Inspection

- **`sample_1.pdf`** — Pages `[6]`: Detected potential flattened or orphaned table fragment outside detected table grid.
- **`sample_2.pdf`** — Pages `[3]`: Detected potential flattened or orphaned table fragment outside detected table grid.
- **`sample_4.pdf`** — Pages `[2, 3, 4, 5, 6, 7, 8]`: Detected corrupted/uncertain numeric token(s): I5,00,0; Detected corrupted/uncertain numeric token(s): I5,00,0, I5,00,0; Detected corrupted/uncertain numeric token(s): I5,00,0, I5,00,0, I5,00,0; Detected potential flattened or orphaned table fragment outside detected table grid.
- **`sample_5.pdf`** — Pages `[9]`: Detected corrupted/uncertain numeric token(s): I1,00,0
