# Iconscout-only Concept Crawl

This pipeline is locked to **Iconscout illustrations only**.

## Required files
- `vocab_crawl/sources/concept_groups.json`
- `vocab_crawl/sources/concept_assets.json`

## Rules
- `provider` must be `iconscout`
- URL host must be one of:
  - `iconscout.com`
  - `cdn-iconscout.com`
  - `ik.imagekit.io` (Iconscout CDN)
- Portrait images are rejected (`width < height`)

## Run
```powershell
python vocab_crawl/download_vocab_concept_images.py --limit 1000
```

## Result
- One concept image at `assets/vocab_concepts/<concept>.png`
- Shared to many words at `assets/vocab/<word>.png`
- Report at `assets/vocab/_vocab_concept_report.json`
