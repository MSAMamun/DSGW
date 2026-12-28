# Dual-State Generative Watermarking (DSGW)

**Verifying Checkpoint Claims Against Image References Under Recompression and Identifier Transfer**

Md. Selim Al Mamun and Fatema Akhter · Research materials for manuscript v49

A valid identifier can retrieve a record for the wrong image. In this experiment 6,066 of 6,272 directed transfers retrieved their intended record. The verifier accepted 21, or 0.335% of attempts and 0.346% of intended retrievals. These are two denominators for the same events. The signature authenticates the issuer's claim. It does not attest to the weights active at generation.

[Supplementary material, Figures S1–S15 and selected cases](docs/DSGW_v49_Supplementary_Material.pdf)

The linked PDF is a compressed reading copy. For the exact original, run `python restore_pdf.py` from the repository root. It combines the eight binary parts in docs/original, checks SHA-256 and writes the full 16-page PDF at the repository root. Use the original for detailed image inspection.

Version 1.0.1 updates the supplement and documentation for manuscript v49. The experimental data, analysis scripts and reported results are unchanged. The color annotations came from a single model without independent human validation. The archived labels do not identify the annotation model or its version. CLIP was used for the image comparison.

## Reproduce the analysis

Use a fresh Python 3.12 virtual environment. From the repository root run

    python -m pip install -r requirements.txt
    python replay.py
    python bootstrap.py
    python carrier.py

These CPU checks use the supplied measurements. Do not use Python optimization flags. The dependency pins describe the replay environment. The first script verifies file checksums, public signatures, protocol binding and the decision logic on 18,816 rows. The second reproduces transfer and transformation rates and paired contrasts by resampling 199 prompts 2,000 times with seed 42. The third tests the direct RGB carrier on a synthetic input, without VAE reconstruction.

Expected clean, JPEG90 and JPEG70 acceptances are 1,520, 1,499 and 1,158 out of 1,568 each. The center crop had no intended reads. Conditional acceptance given retrieval is undefined there. The fixed and guided occlusion procedures accepted 14 and one release respectively.

## Evidence map

- data/heldout_predictions.csv, family_confidence_intervals.csv, paired_method_differences.csv — passive predictions and uncertainty. Filter complete_matched before comparing. Average the three ResNet fit metrics for the family estimate.
- control32, cell34, paired35, registry36 and ablation22 CSVs — development summaries and retrospective calibration. Keep these separate from held-out results.
- protocol.json, issuer.hex, registry.json — fixed policy, public Ed25519 key and signed records. A handle indexes a record and signature. The public key verifies signatures relative to this archive. It provides no external proof of issuer identity.
- decisions.csv and quality.csv — original query decisions and fidelity. transform_transfer.csv, rates.csv and contrasts.csv — additional transformations and matched transfers. Each query has an issued handle, decoded handle, intended retrieval flag, distance and final decision. Missing distances follow failed lookup. The inclusive patch threshold is 0.017252.
- occlusion.csv — per-release endpoints. color.csv — unsigned exploratory comparison using model-generated color annotations, separate from the signed transfer study. carrier49.csv and carrier50.csv — matched development configurations, with raw-mode TrustMark Q.
- experiments/ — original research scripts for issuance (44), transfer (45), occlusion (46), unsigned comparisons (48) and external carriers (49–50). They depend on the original Kaggle workspace, model files, upstream manifests and earlier cells. Some fetch models or write outputs. Use the root scripts for standalone verification.

## Scope and rights

This release supports replay from logged decoder outputs and distances. It does not retrain the adapters, regenerate images or recompute CLIP features. Raw feature arrays, private signing keys, pretrained weights and COCO photographs are excluded. Obtain third-party data and models from their providers under the applicable terms. The authors have not designated an open-source license for this release. Contact the authors about reuse.
