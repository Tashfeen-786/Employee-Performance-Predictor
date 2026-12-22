# Fairness Audit — Summary

Model: production classifier | Positive class = 'High' band

## By department
- Highest 'High' selection rate: **Customer Support** (31.8%)
- Lowest : **Human Resources** (0.0%)
- Absolute gap: **31.8%**

## By job_level
- Highest 'High' selection rate: **L4** (32.5%)
- Lowest : **L1** (15.1%)
- Absolute gap: **17.4%**

## By gender
- Highest 'High' selection rate: **Male** (23.8%)
- Lowest : **Non-binary** (0.0%)
- Absolute gap: **23.8%**

## Important limitations
- A small statistical gap does NOT prove the model is unbiased; a large gap is evidence of a problem, not of its cause.
- Labels come from a synthetic process that itself contains a simulated historical inequity (see dataset provenance) — in production, biased labels produce biased models.
- Gender is used ONLY for this audit and is excluded from model inputs.
- Every model output must be reviewed by a human before any decision.

---
Developed by Mohammad Tashfeen