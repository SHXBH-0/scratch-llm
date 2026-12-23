# Dataset Card: Machine Learning Undergraduate Curriculum Corpus

## Dataset Summary
The dataset consists of curated, legally verified open educational resources (OER) and reference textbooks on Machine Learning, Deep Learning, Transformer Architectures, Evaluation Metrics, and Course Handbooks.

## Source Register & Licenses
| Source ID | Title | License | Document Type |
| :--- | :--- | :--- | :--- |
| `ml_textbook_supervised` | Foundations of Supervised Machine Learning | CC-BY-4.0 | Reference Textbook |
| `ml_textbook_neural_networks` | Deep Learning and Neural Architectures | CC-BY-4.0 | Reference Textbook |
| `ml_textbook_transformers` | Transformer Architecture and Causal Language Modeling | CC-BY-4.0 | Theoretical Notes |
| `ml_textbook_evaluation_metrics` | Comprehensive Evaluation Metrics for Machine Learning | CC-BY-4.0 | Formulation & Math |
| `ml_course_handbook` | CS401 Course Handbook and Practical Syllabus | Institutional OER | Curriculum Guide |

## Data Splits & Leakage Audit
- **Train:** 27 passages (80%)
- **Validation:** 3 passages (10%)
- **Test:** 4 passages (10%)
- **Sentence-Level Data Leakage:** **0.00%** (Verified via exact n-gram and sentence hashing audits)
- **PII Scrubbing:** All student emails and phone numbers sanitized using regex redaction.
