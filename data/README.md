# Bongo-AGI v1.0 — Training Data

SFT dataset for QLoRA fine-tuning of Qwen/Qwen2.5-Coder-1.5B-Instruct.

## Files

| File | Pairs | Notes |
| --- | --- | --- |
| `seed/seed.jsonl` | 184 | Hand-written, original, CC0-style (see Licence) |
| `train.jsonl` | 17,369 | 90% split, seed 42 |
| `val.jsonl` | 1,930 | 10% split, seed 42 |
| **Total** | **19,299** | seed 184 + project-mined 728 + public 18,387 |

## Sources

1. **Seed set (184 pairs)** — hand-written by the Bongo-AGI team for this project.
   Categories: Python 45, PHP/Laravel 48, JavaScript 27, SQL 25, debugging 18,
   refactoring 13, explaining code 8. Every pair has
   `{"instruction", "input", "output", "category"}`.
   The first 84 pairs are the v1.0 originals; 100 new pairs were added
   2026-12-06 (Laravel/PHP 30, Python 25, SQL 15, JavaScript 15, debugging 8,
   refactoring 7). All 31 new Python code blocks were executed with
   Python 3.12.3 and ran clean (0 failures). All 39 new PHP snippets pass
   `php -l` on PHP 8.3.6; 3 are class-method excerpts (shown as file excerpts,
   not standalone scripts) — the same convention as the original `store`
   fragment. 11 of the new JavaScript blocks ran clean under node; the rest
   need a browser (DOM/fetch/localStorage).
2. **Project-mined pairs (728 pairs)** — mined read-only from the user's own
   Laravel projects: `~/workspace/railway-eticket`, `~/workspace/ecommerce-app`,
   `~/workspace/fleet-rental-erp-v2`. 113 PHP files scanned, 312 methods and
   112 routes found, 736 pairs generated, 8 removed as duplicates. Two pair
   types per method: "write this function" (reproduce the real method) and
   "explain this code" (template explanation grounded in the method's name,
   parameters, return type and referenced models). Route pairs reproduce the
   real route definition.
   The "explain" outputs for mined pairs are template-generated, not
   hand-written — they are accurate about signature/return/models but generic
   in wording. Nothing was written to the project directories.
3. **Public dataset (18,387 pairs)** —
   `iamtarun/python_code_instructions_18k_alpaca` on Hugging Face
   (Apache-2.0 licence per its dataset card), loaded with
   `--include-public` (default cap 20000 = the full set). 18,612 rows
   available; 50 duplicate instructions removed by instruction hash;
   105 rows dropped by the secret filter (instructional code containing
   example passwords/keys). **Spot-check (honest):** a random sample of 50
   public Python examples — 45 compile clean, 32 executed clean out of 34
   that could be run, 2 execution failures, 16 skipped (heavy deps like
   tensorflow, network, files, interactive input, or Python 2-era `print`
   statements). The public set is noisy in places; only that 50-row sample
   was executed — the other ~18k rows were schema-checked and
   secret-scanned, not run.

## Category breakdown (train + val)

| Category | Total |
| --- | --- |
| python | 18,432 |
| php_laravel | 464 |
| explaining | 320 |
| debugging | 18 |
| javascript | 27 |
| sql | 25 |
| refactoring | 13 |

## Dedup method

SHA-256 of `instruction + "\n" + output` globally (8 duplicates removed),
plus SHA-256 of the normalized instruction for public rows (50 duplicate
instructions removed). Split is a 90/10 shuffle with seed 42.

## Secret scan

Before writing, the builder **drops** rows matching (case-insensitive):
`password = "..."`, `api_key`/`api-key`, `secret = "..."`, `token = "..."`,
`APP_KEY =`, `AWS_SECRET_ACCESS_KEY`, `sk-...` keys, `ghp_...` tokens,
`-----BEGIN ... PRIVATE KEY-----`, `DB_PASSWORD = ...`. In this build 105
public rows were dropped this way (0 seed, 0 project-mined). The final
train/val files contain **0 secret-pattern hits** (verified by an
independent re-scan).

Excluded outright (never read): `.env`, `.env.*`, `storage/`, `vendor/`,
`node_modules/`, `.git/`, `tests/`, `database/`. Only `app/` and `routes/`
PHP files are mined.

One pattern note: the placeholder check matches a bare word `xxx` only —
`01XXXXXXXXX` in a Bangladeshi mobile-number validation message is real
code, not a placeholder, and is kept.

## Learning data (separate from this dataset)

User corrections captured by `feedback.py` land in
`data/learned/learned.jsonl` (dedup + secret scan, same rules). `learn.py`
top-up trains on those pairs only. No learned pairs exist yet — they are
created by use, not by this builder.

## Licence

- Seed set: original work written for Bongo-AGI v1.0; treat as CC0 / public
  domain — free to use for training.
- Project-mined pairs: derived from the user's own projects (railway-eticket,
  ecommerce-app, fleet-rental-erp-v2), owned by Shiboshree Roy.
- Public dataset: `iamtarun/python_code_instructions_18k_alpaca`,
  Apache-2.0 as listed on its Hugging Face dataset card.

## Build

```bash
# Full build (seed + project mining + full public set; this is what train.jsonl/val.jsonl are)
python3 data/build_dataset.py --output data/ --include-public

# Seed only (184 pairs -> 166 train / 18 val)
python3 data/build_dataset.py --seed-only

# Quick run: public data capped at 200
python3 data/build_dataset.py --output data/ --include-public --seed-subset
```

No harmful, illicit, jailbreak or wrongdoing content is included — coding
instruction data only.
