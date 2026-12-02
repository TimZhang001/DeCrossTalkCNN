# AGENTS.md

MicroLED cross-talk removal. A small U-Net learns a per-pixel multiplicative correction `c(x,y)`, so `pred = (1+u)·c` with `u = w/mean(w) − 1`. `*_W255_cBrt_Org.tif` (OWAT-1) or `Brt_W255.tif` (OWAT-0) is the only deployment input; the matching Merge image is training truth. The downstream goal is bright/dim/dead detection.

## Verify

There is no test suite, lint, typecheck, or packaging config. Run commands from the repo root.

- `python model/model.py` — cheap self-check; expect `params 58209 ... init pred 1.0 1.0`.
- 1-fold smoke (seconds on GPU):
  ```bash
  python -c "import train as T; e=T.Experiment(cfg=T.TrainConfig(epochs=1), tag='smoke'); r=e.run_fold('R026608A07AL08', save_ckpt=False); print(r[0]['relmae'])"
  ```
- `python train.py --mode full --device cuda:0` — deployment model -> `result/ckpt/full_W.pt`.
- `python run_eval.py --gpus 4` — 29-fold leave-one-panel-out -> `result/out/cnn_W.json`. It has no `--root` or hyperparameter flags; edit `ROOT`/`TrainConfig` in the script to change either.
- `python infer.py --ckpt <ckpt> --in <W255 file|R1 dir> --out result/out_demo [--save-c] [--score]`
- `python detect.py --in result/out_demo [--raw] [--score] [--save-tier]`; add `--ckpt` and point `--in` at W255 to infer first.
- OWAT-0 (R/G/B, multiple shots per panel): `python experiments/run_owat0.py --gpus 4` → JSON/ckpt under `result/OWAT-0_20261130/`; then `python experiments/make_figs_owat0.py` and `python experiments/make_report_owat0.py` → `doc/OWAT-0_20261130/`.

## Data and artifacts

- Datasets: `Dataset/OWAT-1_20261201/{R1,R2,R026602A12-JKP-1116-D}` (29/26/30 panels, one shot each) and `Dataset/OWAT-0_20261130/{R,G,B}` (9/10/4 panels but 43/45/20 shots; 576×768). `train.py`/`run_eval.py` default to OWAT-1 R1; `experiments/run_owat0.py` handles OWAT-0 with panel-based folds (all shots of a panel stay together).
- Layouts: OWAT-1 is `<panel>/BrtImage/` with `*__Brt_Merge.tif` (truth) and `*_W255_cBrt_Org.tif` (input); OWAT-0 is `<ch>/<ch>-1BY12-AOI22-<panel><shot>/0/` with `Brt_1BY4_Merge.tif` and `Brt_W255.tif`. Ignore `WBY4*`, `G0*`, and `Brt_W255_CrosstalkRemove.tif` for training/inference; the last is read only by `eval_vendor_owat0.py` as the vendor baseline. Discovery excludes `_decnn`, `_tier`, `_c` outputs — preserve that when adding suffixes.
- `Dataset/` and `result/` are gitignored (`.tif`/`.pt` are local only). Existing OWAT-1 artifacts live under `result/OWAT-1_20261201/`, OWAT-0 under `result/OWAT-0_20261130/`; `infer.py` auto-search checks only `result/ckpt/`, so pass `--ckpt` for archived weights.
- OWAT-1 experiments chain: `run_experiments.py` (fixed dataset keys; writes `result/report/*.json`) -> `make_report.py` (asserts all exp1/exp2/exp3 JSONs exist) -> `make_figs.py` -> `md2pdf.py` (requires Microsoft Edge). Report scripts still target `doc/` and `doc/figs/`, while current reports/figures are under `doc/OWAT-1_20261201/`.
- OWAT-0 experiments chain: `run_owat0.py` -> `result/OWAT-0_20261130/report/*.json` and `ckpt/`; `eval_vendor_owat0.py` scores the vendor baseline `Brt_W255_CrosstalkRemove.tif`; then `make_figs_owat0.py` -> `make_report_owat0.py` (detailed) and `make_report_owat0_concise.py` (exp1/2 only) -> `doc/OWAT-0_20261130/`. Folds are by panel, not shot; summary metrics are panel-weighted (shots averaged within a panel first).

## Invariants

- Normalize with `u = w/mean(w) − 1` and `t = m/mean(m)`. Do not merely subtract the mean. Never re-normalize patches by patch mean: thresholds are defined on the global-image-mean ratio, and patches are only spatial windows.
- Network input is `[10u, X, Y]`; X/Y are **full-image absolute** coordinates in [-1,1], not patch-relative. Flips must negate the matching coordinate channel. `OWATDataset` infers `H, W` from the first sample (OWAT-1 512×400, OWAT-0 576×768); `Experiment` builds `InputBuilder` from the dataset shape. Don't reintroduce global `D.H/D.W` in patch sampling or inference.
- Split by panel (`PanelSplitter`), never by image or patch; this avoids PSF leakage. `--mode eval` is the only valid accuracy evidence; `--mode full` sees all panels and is for deployment only.
- `detect.TIER_*` is the single source of truth for bright/dim/dead thresholds; `model/loss.py` imports it. Detection is defined on absolute brightness; use `tier_map_ac()` for zero-mean `u` (`tier_map()` rejects mean <= 0).
- Evaluation restores brightness with truth mean (`pred * m.mean()`); inference uses input mean (`pred * w.mean()`). `relmae_free` is invariant to global gain, so this difference is intentional.
- `Net.forward()` returns raw head `d`; call `net.output(x)` to get `(pred, c)`, with `c = 1 + 0.5*tanh(d)`. A zero-init head starts at identity. Checkpoints embed architecture, so `Net.load()` restores `base/convs/kernel/pad`; `Net()` alone is base16 (58,209 params), training defaults to base32 (231,617).
- `detect.py --save-tier` writes `<name>_tier.tif` into the parent directory of `--in` (for a directory input, outside that directory).

## Documentation drift

- Comments, docs, and report text are Chinese; keep new user-facing writing consistent.
- README and stored reports describe 100 epochs; `TrainConfig.epochs` is now 200. Treat code as truth before quoting protocol or numbers.
- README claims `result/out/cnn_W.json` is tracked, but `.gitignore` currently ignores it; don't assume acceptance data is in git.
