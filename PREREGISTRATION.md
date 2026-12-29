# E-III CoverStream pre-registration (draft; frozen before the first main GPU launch)

Items marked **[pilot]** are fixed by the pilot on the validation split only and recorded here with
the pilot's commit before the main runs. Later changes are listed in §9 with reason and date.

## 1. Questions and targets
Q1. Does a bit-payload version of the hiding network (TransXFuse), trained through a
generic lossy-channel pool, carry a 1,024-bit AES-256-GCM + Reed-Solomon payload through the
calibrated channels of four social platforms (Instagram, X/Twitter, WhatsApp, Telegram)?
Q2. Does a per-platform LoRA adapter on the frozen backbone raise post-channel bit accuracy over
(a) no adapter and (b) one adapter shared by the four platforms?
Q3. Which simulator components matter (resize, tone, sharpening, platform quantisation tables,
chroma subsampling), judged on the full calibrated channel?
Q4. Does a preference-conditioned (Pareto) head trace the payload / quality / detectability trade-off,
compared with fixed weights? How detectable are the stego images to a freshly trained SRNet, and does
encrypting the payload change detectability?
Q5. Encoder latency (512 x 512, RTX 4090) and the accuracy cost of a pruned + INT8 decoder.
Proposal targets (hypotheses, from the project proposal): post-upload bit accuracy >= 97 %
on four platforms (cited baseline 82 %); encoder latency <= 30 ms (cited 55 ms); detection AUC
reported. Missed targets are reported as missed.

Deviation from the proposal, fixed now: E-III freezes the E-II StegForensic backbone, which does not
exist yet; this study uses the E-I TransXFuse N = 1 weights (Zenodo 22965118), seed-matched
(backbone seed k initialised from paper-1 seed k). TikTok is not in the public calibration data
(FODB); Telegram takes its place and Facebook is evaluated as an unseen platform (no adapter).

## 2. Data
Training: the paper-1 pool (100,000 COCO train2017 images, SHA-256 checked, see
transxfuse-image-hiding). Validation: paper-1 validation split, first
256 images (256 px). Test: COCO val2017, first 1,000 images (256 px) and DIV2K valid (100 images,
centre square resized to 1,024 px, embedded through `embed_highres`). Steganalysis: last 4,000 images of
the training pool (detector training/validation, 90/10) and the 1,000 COCO test covers (detector test).
Channel calibration: Forchheim Image Database (FODB), originals and their Facebook, Instagram, Telegram,
Twitter and WhatsApp versions; real round trips: 200 DIV2K 1,024 px stego images per platform,
uploaded and downloaded by hand (never by the code).

## 3. Model and payload
1,024 channel bits per image = one RS(128, 64) codeword over GF(256) of nonce(12) || AES-256-GCM
ciphertext(36) || tag(16). Message encoder: 32 x 32 bit grid, three x2 upsampling stages to 256 px.
Bit head: three stride-2 convolutions back to 32 x 32. Pareto head: MLP (3 -> 64 -> 2C) FiLM after each of
the four gated injections, zero-initialised. LoRA: rank 8, alpha 8, every Linear and non-grouped Conv2d of
TransXFuse and the bit head (FiLM excluded); B zero-initialised.

## 4. Recipe
Stage 1 (backbone, `cs_bb`): 10,000 steps, batch 16 covers at 256 px, AdamW lr 3e-4 (paper-1 lr), 500-step
warm-up, cosine to 3e-6, clip 1.0, bf16 autocast; curriculum hold 1,000 / ramp 2,000 steps (as paper 1);
generic channel pool (upload scale {1, 2, 4}, resize ratio U[0.5, 1], tone gain U[0.94, 1.06] and gamma
U[0.9, 1.1], unsharp amount U[0, 0.6] sigma U[0.6, 1.6], IJG JPEG Q ~ U{50..95}, 4:2:0 or 4:4:4);
objective in `src/coverstream/train.py` with lambda_bits = 1, lambda_q = 1 (MSE x 100 + LPIPS),
lambda_det = 0.1 against a jointly trained light steganalyser (from the end of the curriculum);
preferences w ~ Dirichlet(1, 1, 1) per sample.
Stage 2 (adapter, `cs_ad_<platform>`): backbone frozen, LoRA only, 4,000 steps, lr 5e-4, 200-step warm-up,
no curriculum, the platform's calibrated differentiable channel.
**[pilot]** batch size / micro-batching on a 24 GB GPU; step budgets above if throughput differs from the
estimate by more than 30 %.

## 5. Runs
| rows | config | seeds |
|---|---|---|
| main | cs_bb; cs_ad_{instagram, twitter, whatsapp, telegram} | 0, 1, 2 |
| ablation | cs_ad_shared (one adapter, four platforms) | 0 |
| ablation | cs_ad_instagram_no{resize, tone, sharpen, tables, chroma} | 0 |
| ablation | cs_bb_fixed (no Pareto head, fixed w = 1/3) | 0 |
| ablation | cs_bb_scratch (no paper-1 initialisation) | 0 |

## 6. Checkpoint rule and kill rules
Validation every 1,000 steps (adapters every 500) at w = (1/3, 1/3, 1/3) on the validation images:
S = 100 x mean bit accuracy over the run's validation channels + 0.5 x min(stego PSNR, 40 dB).
Highest S -> best; final always kept. Kill: non-finite loss; 20 consecutive non-finite gradient norms;
no improvement in 10 validations.

## 7. Test protocol
Once per run after training (`coverstream.evaluate`): channels PNG, JPEG 90/75/50 and every calibrated
platform (libjpeg/Pillow implementation of the profile); payload = real AES-256-GCM ciphertext with RS
parity 32 / 64 / 96 bytes (backbones) or 64 (adapters); metrics: stego PSNR, SSIM, LPIPS, l_inf; bit accuracy;
message success (authenticated plaintext recovered). Pareto grid of 9 preference vectors on 200 COCO images.
Fresh SRNet (Boroumand et al. 2019), 20 epochs, trained per evaluated configuration; AUC and P_E on the
COCO test pairs: cs_bb seeds 0-2 at w = centre; seed 0 at w = (0.2, 0.2, 0.6) and (0.8, 0.1, 0.1);
seed 0 with unencrypted text payload (the +/-AES ablation). Latency: `coverstream.latency` on seed 0.
Real round trips: the four adapters (seed 0) and the backbone on 200 DIV2K images per platform.
Statistics: means over seeds with t-based 95 % CIs; paired per-image comparisons (Wilcoxon signed-rank,
bootstrap CI of the mean difference) for adapter vs none vs shared.

## 8. Reporting
Missed targets reported as missed; title, abstract and claims follow the measured results. Cited
literature numbers appear only in a separate table.

## 9. Deviations
- 17 Dec 2026 (before main runs): backbone checkpoint selection (section 6) uses the platform validation
  channels with the provisional literature profiles (calib/platforms_provisional.json), because FODB calibration
  is not yet available. Adapters and all test-time evaluation use the calibrated profiles; if calibration is
  impossible, the provisional profiles are used throughout and labelled as such in the paper.
- Compute: 48 GB GPUs (training needs 36.9 GB with channels on; pilot r/pilot_rob-s0).
- 18 Dec 2026: fresh SRNet reached AUC 1.0 on cs_bb (seeds 0-2, centre w), at w = (0.2,0.2,0.6), (0.8,0.1,0.1),
  (0.05,0.05,0.9), with unencrypted text, and on the exploratory stealth probe cs_bb_stealth (10x detectability weight).
  Decision (18 Dec): the paper is reframed as robust, encrypted data hiding over social-media
  channels; undetectability is not claimed, and the steganalysis results are reported in full as a limitation.

- 18 Dec 2026 (after the adapter results, before any real upload): real round trips use the shared adapter
  (cs_ad_shared, seed 0) and the backbone (cs_bb, seed 0), 200 DIV2K train images per platform each, instead of
  the four dedicated adapters. Reason: the dedicated adapters did not beat the shared one on the calibrated
  channels (docs/RESULTS.md, Table 1). Same upload count (1,600).
