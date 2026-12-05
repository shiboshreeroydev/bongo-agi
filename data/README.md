# Bongo-AGI v1.0 — Training Data

SFT dataset for QLoRA fine-tuning of Qwen/Qwen2.5-Coder-1.5B-Instruct.

## Files

| File | Pairs | Notes |
| --- | --- | --- |
| `seed/seed.jsonl` | 84 | Hand-written, original, CC0-style (see Licence) |
| `train.jsonl` | 731 | 90% split, seed 42 |
| `val.jsonl` | 81 | 10% split, seed 42 |
| **Total** | **812** | seed 84 + project-mined 736 − 8 duplicates |

## Sources

1. **Seed set (84 pairs)** — hand-written by the Bongo-AGI team for this project.
   Categories: Python 20, PHP/Laravel 18, JavaScript 12, SQL 10, debugging 10,
   refactoring 6, explaining code 8. Every pair has
   `{"instruction", "input", "output", "category"}`.
   All 28 Python code blocks in the seed were executed with Python 3.12.3 and
   ran clean (0 failures). All 6 standalone PHP snippets passed `php -l` and
   ran clean on PHP 8.3.6; the remaining PHP snippets are Laravel class/method
   excerpts (shown as file excerpts, not standalone scripts) — 10 of those
   also pass `php -l` when wrapped with `<?php`. One method fragment
   (the `ProductController::store` example) is intentionally shown without its
   enclosing class.
2. **Project-mined pairs (736 pairs)** — mined read-only from the user's own
   Laravel projects: `~/workspace/railway-eticket`, `~/workspace/ecommerce-app`,
   `~/workspace/fleet-rental-erp-v2`. 113 PHP files scanned, 312 methods and
   112 routes found. Two pair types per method: "write this function"
   (reproduce the real method) and "explain this code" (template explanation
   grounded in the method's name, parameters, return type and referenced
   models). Route pairs reproduce the real route definition.
   The "explain" outputs for mined pairs are template-generated, not
   hand-written — they are accurate about signature/return/models but generic
   in wording. Nothing was written to the project directories.
3. **Public dataset (0 pairs in this build)** — optional loader for
   `iamtarun/python_code_instructions_18k_alpaca` on Hugging Face
   (Apache-2.0 licence per its dataset card), enabled with `--include-public`.
   Not included in the current build: the `datasets` library is not installed
   in this environment, so the loader prints an error and continues with
   0 public pairs. Install it (`pip install datasets`) and re-run with
   `--include-public --max-samples 2000` to add up to 2,000 public pairs
   (`--seed-subset` caps it at 200 for quick runs).

## Category breakdown (train + val)

| Category | Total |
| --- | --- |
| php_laravel | 434 |
| explaining | 320 |
| python | 20 |
| javascript | 12 |
| sql | 10 |
| debugging | 10 |
| refactoring | 6 |

## Dedup method

SHA-256 of `instruction + "\n" + output`. 8 duplicates were removed in the
current build (identical method/route pairs mined from more than one project).
Split is a 90/10 shuffle with seed 42.

## Secret scan

Before writing, the builder asserts zero matches (case-insensitive) for:
`password = "..."`, `api_key`/`api-key`, `secret = "..."`, `token = "..."`,
`APP_KEY =`, `AWS_SECRET_ACCESS_KEY`, `sk-...` keys, `ghp_...` tokens,
`-----BEGIN ... PRIVATE KEY-----`, `DB_PASSWORD = ...`.

Excluded outright (never read): `.env`, `.env.*`, `storage/`, `vendor/`,
`node_modules/`, `.git/`, `tests/`, `database/`. Only `app/` and `routes/`
PHP files are mined. In the current build 0 mined pairs were dropped for
secret patterns and the final train/val files contain 0 secret-pattern hits
(verified by an independent re-scan).

## Licence

- Seed set: original work written for Bongo-AGI v1.0; treat as CC0 / public
  domain — free to use for training.
- Project-mined pairs: derived from the user's own projects (railway-eticket,
  ecommerce-app, fleet-rental-erp-v2), owned by Shiboshree Roy.
- Public dataset (if enabled): `iamtarun/python_code_instructions_18k_alpaca`,
  Apache-2.0 as listed on its Hugging Face dataset card.

## Build

```bash
# Seed only (84 pairs -> 76 train / 8 val)
python3 data/build_dataset.py --seed-only

# Full build (seed + project mining; this is what train.jsonl/val.jsonl are)
python3 data/build_dataset.py --output data/

# With public data (needs `pip install datasets`)
python3 data/build_dataset.py --output data/ --include-public --max-samples 2000
python3 data/build_dataset.py --output data/ --include-public --seed-subset  # quick: 200 max
```

No harmful, illicit, jailbreak or wrongdoing content is included — coding
instruction data only.
