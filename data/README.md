# Data

## Directory layout

```
data/
├── raw/                  Raw source files — never modified after download
│   └── obligationenrecht.xml
├── interim/              Intermediate artefacts produced by preprocessing
│   └── art<N>.txt        One plain-text file per article (1 686 files)
└── processed/            Final dataset ready for model training
    └── obligationenrecht_corpus.parquet
```

## Provenance

| File | Source | Retrieved |
|------|--------|-----------|
| `raw/obligationenrecht.xml` | [fedlex.admin.ch](https://www.fedlex.admin.ch/filestore/fedlex.data.admin.ch/eli/cc/27/317_321_377/20260101/de/xml/fedlex-data-admin-ch-eli-cc-27-317_321_377-20260101-de-xml-11.xml) — Swiss Code of Obligations (OR), German, version 2026-01-01 | 2026-03-16 |

## Reproducing the data

```bash
# 1. Download raw XML
uv run python scripts/fetch_data.py

# 2. Extract articles to data/interim/ and serialise to data/processed/
uv run python scripts/preprocess.py
```

## Git LFS

`data/raw/*.xml` and `data/processed/*.parquet` are tracked with **Git LFS**.
Run `git lfs install` once before cloning or pulling if you need the actual file
contents locally.
