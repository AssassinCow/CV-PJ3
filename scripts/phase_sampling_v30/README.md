# V30 phase-sampling experiments

The APS-inspired model preserves all 126,289 original F_S parameters. It changes
the shared sampling origin at three stride-2 reductions. The SHIFT control keeps
the original model and adds paired integer shifts after the original M recipe.
This implementation does not claim exact translation invariance with finite
zero padding. It does not invent APS or promise an external accuracy gain.

The signed execution scope and development selection rules are in
`实验规划/PJ3_v30_采样相位主干_实施合同_20261210.md`.

```powershell
& 'C:/Users/LZX/anaconda3/python.exe' -m scripts.phase_sampling_v30.self_check
& 'C:/Users/LZX/anaconda3/python.exe' -m scripts.phase_sampling_v30.runner preflight
& 'C:/Users/LZX/anaconda3/python.exe' -u -m scripts.phase_sampling_v30.runner train --allow-training
```

The last command resumes complete block boundaries using the frozen source
contract and full optimizer/RNG state. Creating `research/phase_sampling_v30_20261210/PAUSE`
requests a pause at the next complete block boundary. No new EMA/SWA state,
external data, full-data refit, test training or automatic submission is enabled.

After both runs finish, read-only old-F_S evaluation and the matched comparison:

```powershell
& 'C:/Users/LZX/anaconda3/python.exe' research/phase_sampling_v30_20261210/audit_and_compare.py
```

Results and decisions remain separate. `raw` versus `CMA` stores different BN
states without changing learned parameters. `b31–40`/`b41–50` summaries describe
trajectories; the deterministic deployment rule retains raw-image, processing,
earlier and fixed-update candidates. No test prediction counts enter selection.
