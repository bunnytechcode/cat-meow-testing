# Why Ancient-Language Decipherment Methods Cannot Directly Decipher Cat Meows

**Author:** Humza Akhtar (BunnyTech Ltd) — Humza@bunnytech.ai  
**Manuscript:** `manuscript/cat-meows-ancient-decipherment-preprints-v5.docx` (and `.pdf`)

This repository contains the analysis code, frozen protocols, input manifests, checksums, numerical results, and figure-generation script supporting the three exploratory empirical stress tests reported in the Preprints.org v5 manuscript. No third-party raw audio files are redistributed; original source recordings remain hosted by their respective repositories.

## Contents

- `manuscript/` — Final Preprints.org v5 Word (`.docx`) and PDF (`.pdf`) manuscript.
- `src/` — Python analysis scripts for:
  - **Test 1 (Acoustic Continuity Trap):** `direct_token_sequence.py`, `direct_token_cross.py`, `direct_token_run_collapse.py`
  - **Test 2 (Out-of-Owner Context Prediction):** `context_expand_sampler.py`, `context_expand_score.py`, `context_order_information.py`, `direct_token_context_order.py`
  - **Test 3 (Harmonic Prominence & Reserve Test):** `direct_harmonic_*.py`, `harmonic_context_reserve_*.py`, `export_harmonic_catalogue.py`
  - **Figures 1–3:** `generate_figs.py`
- `datasets/` — Pinned input manifests, hashes, and transfer receipts (no raw audio).
- `results/` — Protocols, findings summaries, transition catalogues, and verified JSON outputs.
- `figures/` — Rendered publication figures (`fig1_continuity_trap.png`, `fig2_context_logloss.png`, `fig3_harmonic_switches.png`).
- `SHA256SUMS.txt` — SHA-256 integrity checksums for all files in this archive.

## Source Audio Repositories

- **Feline-age corpus** (van Toor et al., 2025): https://github.com/aster-droide/feline-age-prediction (pinned commit `3d02295bef1500d2b2500a124596f77010181391`)
- **CatMeows** (Ludovico et al., 2020, 2021): https://doi.org/10.5281/zenodo.4008297 (CC BY-NC 4.0; analysis mirror `zeddez/CatMeows` revision `c01e5e95c4f371bbff458e9d466754c0b80bceb5`)

## Environment

Tested with Python 3.12.16. See `requirements.txt` for package versions.

## Citation & License

Analysis code and manuscript metadata are prepared for open scholarly archiving alongside the Preprints.org submission. Original third-party datasets remain subject to their own licenses.
