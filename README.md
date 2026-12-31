# Constrained residual redistribution (CRR)

CRR modifies the difference between the noise predictions of a base and a style-adapted diffusion model. Near strong content gradients it attenuates high frequencies, retains a fraction of the low frequencies and rescales the result toward the original residual norm. The standard setting uses a retention factor of 0.4 and a rescaling cap of 1.5.

## Check the numerical results on CPU

Python 3.10 and the included CSV files are sufficient for the analysis with NumPy and SciPy. Run these commands from the repository root in a fresh environment.

```sh
python -m pip install -r requirements.txt
python analyze.py
python analyze_controls.py
```

The analysis pairs outputs by content ID, checks all 96 archived comparisons and totals the votes for each question. It uses 20,000 paired bootstrap draws, Wilcoxon signed-rank tests and Holm adjustment across five primary outcomes per contrast and adapter. The seed for the main comparisons is 20261224. The development gain ratio uses 20261228.

| Adapter | Held-out inputs | Mean Edge-F1 change | Strict wins | Change in mean cumulative norm |
| --- | ---: | ---: | ---: | ---: |
| Cartoon | 50 | +0.0153 | 40 | −8.2% |
| Oil | 30 | +0.0819 | 30 | +5.6% |
| Pastel | 30 | +0.0616 | 30 | −0.9% |

The contrast is default CRR minus uniform scaling at unit gain. Oil and Pastel share 30 inputs. Across 18 pairs, ten raters chose CRR in 135 of 180 structure judgments and 121 of 180 overall judgments. Votes on the same items and from the same raters are dependent.

## Follow-up controls

The complete archive covers 1,450 outputs. The original 810 dual-branch runs and 60 StyleID results are unchanged. The 580 follow-ups reuse the same photographs. Use the combination of suite, sample ID and treatment name as the key.

- The first 300 runs add five scalar gains from 0.5 to 0.9 for Oil and Pastel.
- The next 240 Group B runs apply a linear ramp from 0.6 to 1.0 over 100 steps, switch off rescaling after guidance, or raise the spatial gate gain to 1.1 or 1.2. The last 40 runs vary the amplification cap on ten Cartoon development inputs.
- `analyze_controls.py` checks the full treatment inventory and verifies Edge-F1 from precision and recall for 850 observations. It reports mean scores, paired changes, retained gains and interpolation coverage. The scalar curves use seed 20261230. The remaining paired draws use seed 20261231. Intervals are pointwise, with 20,000 content-level draws. The script withholds interpolated contrasts below 95% coverage.
- `plot_controls.py` uses the supplied measurements to write two vector plots under `outputs/figures/`. Install Matplotlib separately for this optional step.

The fraction of the mean contour gain retained after rescaling was 57.1% for Oil and 55.1% for Pastel. Both mean gains use uniform scaling at unit gain as the baseline. The Cartoon development control filters before guidance, while the Group B controls hold the order after guidance fixed.

## Data files

- `coco_val2017.csv` maps 100 local identifiers to [COCO val2017](https://cocodataset.org/#download) images, splits and SHA-256 digests. Ten images are developmental, 80 are held out and ten are reserved. `coco_objects.csv` records non-crowd counts, categories and COCO license IDs.
- `reference_inventory.csv` lists 689 local files. Use the 688 rows marked included. The excluded output.png depicts a test scene. The collection is attributed to WikiArt. Local names and digests cannot identify every original artwork page or establish adapter training membership. The sensitivity analysis uses 675 unique digests.
- `per_image.csv` contains 810 measurements from 29 treatment-by-suite combinations, including 120 developmental outputs. `paired_stats.csv` stores the tests. The two KID/FID files cover all nine Cartoon treatments with the main and deduplicated inventories.
- `followup.csv` adds 580 rows in the same format as `per_image.csv`. `edge_details.csv` covers 780 Group B outputs and 70 development outputs used for the cap analysis. Counts are per 1,000 image pixels. Columns with the suffix `_dens` use the area of the indicated region. The thresholds for low, high and flat regions are W ≥ 0.5, W < 0.5 and W ≥ 0.8. The flat region overlaps the low-gradient region.
- `edge_grid.csv` summarizes 15 combinations of Canny thresholds and matching windows (side length 2 × radius + 1). `holm15.csv` reports joint adjustment across the three primary contrasts. `preference_sensitivity.csv` gives aggregate results from resampling raters and scenes. `archive_times.csv` records original sampling times. `control_audit.csv` gives run diagnostics and output hashes for the 280 ramp, rescaling, spatial and cap controls.
- `styleid_per_image.csv` holds 60 external comparisons from [StyleID](https://github.com/jiwoogit/StyleID/tree/d4ea655dc1f7b19e0eac9553ad087132d18bb96f). This independent baseline used 50 DDIM steps, unconditional inversion, initial AdaIN, query mixing 0.75, temperature 1.5 and decoder layers 7–11.
- `item_votes.csv` contains aggregate counts per pair. In `rated_preferences.csv`, question 1 measures structure and question 2 measures overall preference. The supplied rater-level intervals and signed-rank tests require the individual records to reconstruct. Those records are withheld for privacy.

## Generate images with separately obtained assets

The code targets Linux, Python 3.10, PyTorch 2.0.1 with CUDA 11.8 and Diffusers 0.17.1. Use an isolated research environment and trusted weights. The operator tests run on CPU after installing the inference dependencies.

```sh
python -m pip install -r inference.txt
python -m unittest test_crr
```

The following paths are relative to `assets/`. Models, photographs, artwork, generated images and latent caches are excluded. Obtain assets under the applicable terms. The numerical analysis above remains available without them.

| Path | Contents |
| --- | --- |
| `sd15/` | Local Stable Diffusion 1.5 Diffusers directory, revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` |
| `val2017/` | COCO JPEGs using the filenames in the manifest. The loader also accepts matching RGB PNGs under `data/content_testmore/001.png`, etc. |
| `lora_models/` | The corresponding rank-16 checkpoint. See `protocol.py` for filenames, hashes, prompts and treatments. |
| `inversion_forward_more/002_forward/002/` | Optional original DDIM cache for sample 002. Without it, the program reconstructs the inversion and saves only the 100 required states under the output directory. |

The single-image adapters and reference examples come from [DiffStyler](https://arxiv.org/abs/2403.18461). The exact Cartoon checkpoint and the complete reference collection are external prerequisites for the Cartoon experiments. Their hashes support verification. The repository does not supply download links for these assets.

```sh
python generate.py --suite formal_cartoon_50 --id 002 --arm crr_lam04_g10
python generate.py --suite formal_oil_30 --id 004 --arm scalar_g10
```

Use `--assets` and `--model` to override input directories. Use a fresh `--out` directory after changing assets. The default is `outputs/`. Each run saves the generated image and step summaries. To run all 810 treatments and inputs, use the following loop.

```sh
for suite in formal_cartoon_50 explore10_ablation_cap15 formal_oil_30 formal_pastel_30
do
    python generate.py --suite "$suite" --arm all
done
```

Generate the 580 additional outputs with the same assets and output directory.

```sh
for suite in explore10_ablation_cap15 formal_oil_30 formal_pastel_30
do
    python generate.py --suite "$suite" --arm followup
done
```

Use an individual treatment name such as `no_rescale`, `spatial11`, `ramp06_10` or `uncapped` to run a single control in its respective suite. The ramp uses the execution index starting at zero. The uncapped treatment still rescales. The no-rescaling treatment fixes the scale at one.

The sampler uses [Plug-and-Play feature injection](https://arxiv.org/abs/2211.12572). The three prediction rows represent source, negative and positive conditioning. `crr.py` clips branch differences before guidance. It then applies spatial and spectral modulation to the guided residual. The gain follows the bounded RMS correction. A retention factor of zero skips the FFT.

## Re-evaluate generated files

Install `evaluation.txt` with pip. Add the OpenAI CLIP ViT-B/32 weights (`ViT-B-32.pt`), torchvision AlexNet weights (`alexnet-owt-7be5be79.pth`) and LPIPS v0.1 AlexNet linear weights (`lpips_alex_v0.1.pth`) to `assets/weights/`. The evaluator uses timm pretrained DINO ViT-B/8 and Inception-v3 models. Place the included reference JPEGs under `assets/data/cartoon_muti_1/` and the DiffStyler examples `deer_c1.jpg` and `girl_c1.jpg` under `assets/data/`.

```sh
python -m pip install -r evaluation.txt
python evaluate.py --one
python evaluate.py
python analyze.py --input outputs/main/tables/per_image.csv --output outputs/new_comparisons.csv
python evaluate.py --dedup
```

For a fresh analysis of all 1,390 dual-branch outputs, including regional edge densities, use the following commands. This path keeps the original evaluation tables separate.

```sh
python evaluate.py --include-controls
python analyze_controls.py --input outputs/main/with_controls/tables/per_image.csv
```

The one-image check uses Cartoon 002. The default evaluation uses the original 810 outputs. The deduplicated analysis writes to `outputs/unique/`. The external StyleID results and preference summaries in the analysis remain fixed.

## Verification and limits

On the archived 810 images, the packaged evaluator reproduced every Edge-F1 value. Maximum absolute disagreement across individual image metrics was below 0.0000003. Given the same branch predictions, the CRR update matched the original implementation at all 100 steps for Cartoon 002. Fresh GPU inference can vary even with seed 42 and the same input. One complete run from reconstructed inversion yielded Edge-F1 0.6936 for that image, compared with 0.6925 in the archive. The bundled tables preserve the archived measurements.
