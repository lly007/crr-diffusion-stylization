# Constrained residual redistribution (CRR)

CRR modifies the difference between the noise predictions of a base and a style-adapted diffusion model. Near strong content gradients it attenuates high frequencies, retains a fraction of the low frequencies and rescales the result toward the original residual norm. The standard setting uses a retention factor of 0.4 and a rescaling cap of 1.5.

## Check the numerical results on CPU

Python 3.10 and the included CSV files are sufficient for the analysis with NumPy and SciPy. Run these commands from the repository root in a fresh environment.

```sh
python -m pip install -r requirements.txt
python analyze.py
```

The analysis pairs outputs by content ID, checks all 96 archived comparisons and totals the votes for each question. It uses 20,000 paired bootstrap draws, Wilcoxon signed-rank tests and Holm adjustment across five primary outcomes per contrast and adapter. The seed for the main comparisons is 20261224. The development gain ratio uses 20261228.

| Adapter | Held-out inputs | Mean Edge-F1 change | Strict wins | Change in mean cumulative norm |
| --- | ---: | ---: | ---: | ---: |
| Cartoon | 50 | +0.0153 | 40 | −8.2% |
| Oil | 30 | +0.0819 | 30 | +5.6% |
| Pastel | 30 | +0.0616 | 30 | −0.9% |

The contrast is default CRR minus uniform scaling at unit gain. Oil and Pastel share 30 inputs. Across 18 pairs, ten raters chose CRR in 135 of 180 structure judgments and 121 of 180 overall judgments. Votes on the same items and from the same raters are dependent.

## Data files

- `coco_val2017.csv` maps 100 local identifiers to [COCO val2017](https://cocodataset.org/#download) images, splits and SHA-256 digests. Ten images are developmental, 80 are held out and ten are reserved. `coco_objects.csv` records non-crowd counts, categories and COCO license IDs.
- `reference_inventory.csv` lists 689 local files. Use the 688 rows marked included. The excluded output.png depicts a test scene. The collection is attributed to WikiArt. Local names and digests cannot identify every original artwork page or establish adapter training membership. The sensitivity analysis uses 675 unique digests.
- `per_image.csv` contains 810 measurements from 29 treatment-by-suite combinations, including 120 developmental outputs. `paired_stats.csv` stores the tests. The two KID/FID files cover all nine Cartoon treatments with the main and deduplicated inventories.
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

The one-image check uses Cartoon 002. Full evaluation requires all dual-branch outputs. The deduplicated analysis writes to `outputs/unique/`. The external StyleID results and preference summaries in the analysis remain fixed.

## Verification and limits

On the archived 810 images, the packaged evaluator reproduced every Edge-F1 value. Maximum absolute disagreement across individual image metrics was below 0.0000003. Given the same branch predictions, the CRR update matched the original implementation at all 100 steps for Cartoon 002. Fresh GPU inference can vary even with seed 42 and the same input. One complete run from reconstructed inversion yielded Edge-F1 0.6936 for that image, compared with 0.6925 in the archive. The bundled tables preserve the archived measurements.
