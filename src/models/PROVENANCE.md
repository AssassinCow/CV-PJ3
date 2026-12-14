# Detector implementation provenance

This note covers the four historical controls in [src.models](__init__.py).
For the submitted MSCR-Ferret architecture and the three training ablations, see
[model sources](../../docs/THIRD_PARTY.md) and [submission records](../../results/submissions/README.md).

All four model factories initialize weights randomly. No pretrained model,
teacher, diffusion checkpoint, CLIP encoder, or external feature cache is used.
The output is one binary-classification logit per image, shaped `[B, 1]`.
The training code must define the correspondence between label 1 and AI images.

## Official dedicated detectors

| Model | Official repository and fixed revision | Source model SHA-256 |
| --- | --- | --- |
| NPR | https://github.com/chuangchuangtan/NPR-DeepfakeDetection/tree/781ced3f7ca2cdc69ec9dd4ef27e8d0b3c07752a | `c7663a02a322dc2a68625535b367e8800df42bacca3d0526cafef8c32168c67e` |
| FreqNet | https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection/tree/2c6bd020cda1c0001e7a7d30ebd2dd5c55b5a8b6 | `509149c9862dedd644bb4ae9848cc0809f97fdc82bd20f2574153947b3f8b411` |

NPR source: `networks/resnet.py`. FreqNet source: `networks/freqnet.py`.
Git revision `946dc82` contains the reference snapshots under
`src/models/upstream/` for independent numerical comparison. The source hashes above refer to the
downloaded HTTP response bytes; a local snapshot hash is reported by verification.
Sources were checked on 2026-11-19. No license file was found at the conventional
`LICENSE`, `LICENSE.md`, or `LICENSE.txt` paths at these revisions; no license
grant is inferred. These sources and their papers must be attributed in the
course report.

NPR retains the official nearest-neighbor downsample/upsample residual and the
`2/3` amplitude factor before its 3x3 stride-2 convolution. Its residual network
contains the first two ResNet bottleneck stages, with 3 and 4 blocks. Despite the
upstream factory name `resnet50`, this is not a complete ResNet-50. Input height
and width must be even. The local implementation reports an explicit error for
odd dimensions rather than silently changing image geometry.

FreqNet retains the official spatial/channel high-frequency filtering, four
learned real/imaginary frequency operations, trainable pointwise projections,
and two bottleneck stages. The unconditional `.cuda()` initialization is removed
so device placement belongs to the caller. Its forward pass disables autocast
and uses float32 to keep FFT operations supported for arbitrary spatial sizes.
Leave FreqNet parameters in float32; use trainer autocast rather than `half()`.
This precision adaptation is not a new algorithmic contribution.

The two implementations share a refactored bottleneck implementation. Their
parameter names are compatible with the fixed official model state dictionaries;
the verification script checks strict loading, logits, and training gradients.
It runs on CPU and never fetches weights. FreqNet's reference has only `.cuda()`
removed for the CPU comparison. NPR's reference explicitly uses `pretrained=False`.

## Generic architecture controls

`convnext_tiny` and `swin_t` use the installed torchvision implementations with
`weights=None, num_classes=1`. The training configuration should record the exact
torch and torchvision versions. These models are architecture controls, not
replications of AI-image-detection papers. Standard RGB inputs are expected.

## Input and optimization protocol

Both checked official dataset implementations use RGB tensors with
`mean=(0.485, 0.456, 0.406)` and `std=(0.229, 0.224, 0.225)`. These are fixed
normalization constants, not pretrained weights. The model factory exports them
as `INPUT_MEAN` and `INPUT_STD`; normalization must happen in the data loader.

The official option defaults resize to 256 and crop to 224. Using native-resolution
128 crops on this competition dataset is a deliberate data-protocol adaptation.
It should be compared experimentally and reported; these runs cannot be presented
as reproductions of the original paper's benchmark scores.

The checked official trainers use Adam with betas `(0.9, 0.999)` and no explicit
weight decay. README recipes use batch 32, NPR learning rate `2e-4`, 50 epochs,
learning-rate decay factor 0.9 every 10 epochs; FreqNet uses learning rate `1e-3`,
85 epochs, factor 0.8 every 10 epochs. The trainers stop decaying below `1e-6`.
The option defaults themselves use learning rate `1e-4`, so a README recipe and
an unmodified command-line default are different protocols. Any shared AdamW,
cosine schedule, altered augmentation, or shortened pilot used in this project
must be recorded as an experimental choice rather than an official recipe.

The historical CPU verifier and its results are available in Git revision
`946dc82`. Inspect the saved report from the project root with
`git show 946dc82:src/models/verification_results.json`. It documents
implementation checks for the historical controls. For the current
MSCR-Ferret checks, see the [reproduction guide](../../docs/REPRODUCIBILITY.md).
