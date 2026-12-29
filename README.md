# coverstream-social-media-hiding

Code and results of the article *CoverStream: Encrypted Data Hiding through Social-Media Image Channels with a Calibrated Channel Simulator and Low-Rank Adapters*.

CoverStream hides an AES-256-GCM payload in images and trains through platform channels calibrated on FODB. The reported results use the calibrated simulator; real round trips through the platforms are not included.

## Contents

| Path | Content |
|---|---|
| `src/coverstream/` | payload coding, channel simulator, model, training, evaluation, steganalysis and latency |
| `src/transxfuse/` | hiding backbone, unchanged from `transxfuse-image-hiding` |
| `calib/` | calibrated platform profiles |
| `configs/cs_*.yaml` | one file per run of this study |
| `scripts/` | calibration, tables, paired tests, figures and the round-trip tool |
| `results/` | per-run result files |
| `PREREGISTRATION.md` | study protocol and its deviations |

## Installation

```
pip install -e .[dev] torch-pruning
pytest -q
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- MS-COCO 2017 (https://cocodataset.org)
- DIV2K (https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- the Forensic Image Database FODB (requested from its owners)

## Use

```
python scripts/prepare_data.py --out data
export DATA_DIR=data CKPT_DIR=ckpt OUT_DIR=out
python -m coverstream.train    configs/cs_bb.yaml seed=0
python -m coverstream.train    configs/cs_ad_whatsapp.yaml seed=0
python -m coverstream.evaluate configs/cs_ad_whatsapp.yaml seed=0 mode=channels

# tables from the released results
python scripts/make_results.py
python scripts/paired_tests.py
```

## Archive

Trained models and run outputs are held on Zenodo under the reserved DOI 10.5281/zenodo.25331260. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
