# PJ3 user requirements

- From 2026-12-02 onward, new experiments use ordinary model weights only. Do not create, update, save, evaluate, predict with, or generate submissions from new EMA states unless the user explicitly changes this instruction.
- Preserve historical EMA checkpoints and results. Do not delete or overwrite frozen historical experiment assets.
- For an authorized experiment queue, the assistant stays active in the current conversation, explicitly checks progress about every 20 minutes, and continues through the agreed stages until completion or the user requests a pause. A background monitor is supplementary and does not replace these checks.
- Models train from scratch without pretrained weights or external images. Test images and inferred test labels must not enter training. Do not fit thresholds or fusion weights to test prediction counts.
