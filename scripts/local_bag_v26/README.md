# V26 local RGB image-bag experiment

From the project root using the existing Anaconda Python:

```powershell
& 'C:/Users/LZX/anaconda3/python.exe' -u scripts/local_bag_v26/entry.py preflight
& 'C:/Users/LZX/anaconda3/python.exe' -u scripts/local_bag_v26/entry.py run
```

`run` resumes ordinary model/optimizer/RNG state when available, finishes12000 updates, then reviews candidates and exports. `finish` only performs the post-training review/export after a completed trajectory. A pending block evaluation is recovered without repeating its optimizer updates. A `research/local_bag_v26_20261209/PAUSE` marker requests a stop at a saved block boundary.

fit6800 only, no pretrained weights, external training images, EMA/SWA or full8000 refit. Four native128 crops per training image are aggregated before the image-level loss. Inference uses16 fixed non-overlapping crops and mean logits. Processing occurs before cropping; all class-paired augmentation tickets and crop pixel digests are saved.

Ordinary and training-pool cumulative-BN states remain separate. The latter is not layerwise exact population-moment calibration. Checkpoints are selected over the whole trajectory without test counts. Any system export uses the frozen primary model and existing F_S probabilities at fixed equal weights; it is a two-model result.

Plan and queue under `实验规划/`; configuration, checkpoints and predictions under `runs/V26_LOCAL_RGB_BAG_s17`; experiment contract, reviews, official CSVs and saved-artifact audit under `research/local_bag_v26_20261209`.
