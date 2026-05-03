# s1_benchmark

Mesh-sequence rigging benchmark. Given a mesh sequence and the first-frame
rigging, per-frame optimize the joint transforms so the skinned mesh fits the
target sequence, then evaluate with per-vertex and chamfer distances.

```
run.py
└── src/
    ├── dataset.py    — walks data/rigs/<animal>/<sequence>/rig.npz, pairs with HDF5
    ├── optimizer.py  — local port of ref/dt4d_optimizer/optimizer/ (FK + LBS + Adam fit)
    ├── metrics.py    — local port of ref/dt4d_evaluator/evaluator/ (l1, l2, chamfer_l1, chamfer_l2)
    └── benchmark.py  — Benchmark class + compute_metrics / save_metrics / print_metrics
```

Every ported function carries a `# *ported from ref/<path>:<func>` comment so
you can trace any line back to the original reference source when something
needs to be fixed upstream or compared head-to-head.

## Setup (uv)

```bash
cd s1_benchmark
git submodule update --init --recursive   # fetch ref/dt4d_optimizer and ref/dt4d_evaluator
uv sync                                    # creates .venv/ with torch cu128 + numpy + h5py + tqdm
```

## Run

```bash
uv run python run.py
```

Outputs `results/metrics.json`:

```json
{
  "per_sequence": [
    {"animal": "bear3EP", "sequence": "bear3EP_Idle3",
     "num_frames": 101, "l1": 0.002, "l2": 0.0017,
     "chamfer_l1": 0.0014, "chamfer_l2": 5.8e-6},
    ...
  ],
  "summary": {"l1": ..., "l2": ..., "chamfer_l1": ..., "chamfer_l2": ...}
}
```

Also prints a per-sequence table to stdout.

## Reference modules

The two folders under `ref/` are **git submodules**, pulled from upstream
repositories maintained separately:

| Submodule             | Python package | What it provides                                       |
| --------------------- | -------------- | ------------------------------------------------------ |
| `ref/dt4d_optimizer`  | `optimizer`    | `Rig`, `load_rig`, `fit_sequence` (FK + LBS + Adam)    |
| `ref/dt4d_evaluator`  | `evaluator`    | `l1`, `l2`, `chamfer_l1`, `chamfer_l2`                 |

**The ref folders are not imported directly.** `src/optimizer.py` and
`src/metrics.py` are **hand-ported local copies** of the ref code so we can
modify them freely (add regularization, swap optimizers, change loss,
instrument logging) without forking the upstream repos.

Every ported function is marked with a star comment pointing at its origin,
e.g.:

```python
# *ported from ref/dt4d_optimizer/optimizer/fit.py:fit_sequence
def fit_sequence(rig, verts_seq, v0, n_iters=500, lr=1e-2, ...):
    ...
```

If the math diverges between the local port and the ref, the star comment
makes it explicit where to compare.

### Adding another reference module

Say a colleague gives you a new repo to use as a starting point. For example,
`dt4d_postproc`:

1. **Add the submodule**

    ```bash
    git submodule add <repo-url> ref/dt4d_postproc
    git submodule update --init --recursive
    ```

2. **Inspect the package layout.** Confirm the repo exposes an importable
   Python package or a clearly-scoped set of scripts under
   `ref/dt4d_postproc/`.

3. **Port the functions you need into `src/postproc.py`**, mirroring the
   `src/metrics.py` / `src/optimizer.py` pattern. For every function you
   copy over, add a star comment on top:

    ```python
    # *ported from ref/dt4d_postproc/<file>.py:<func>
    def do_thing(...):
        ...
    ```

    This keeps your local file self-contained and editable while preserving a
    clear pointer back to the reference.

4. **Use it from `src/benchmark.py`:**

    ```python
    from .postproc import do_thing
    ```

5. **Sync upstream updates** when the reference changes:

    ```bash
    git submodule update --remote ref/dt4d_postproc
    # then manually reconcile your local port with upstream edits
    ```

### Keeping submodules in sync

```bash
# Initial clone on a fresh machine
git clone <this-repo> && cd s1_benchmark
git submodule update --init --recursive

# Pull remote changes (all submodules at once)
git submodule update --remote --recursive

# Pin a submodule to a specific upstream commit
cd ref/dt4d_optimizer
git checkout <sha>
cd ../..
git add ref/dt4d_optimizer
git commit -m "pin dt4d_optimizer to <sha>"
```

## Data layout

```
data/rigs/
└── <animal>/
    └── <sequence>/
        └── rig.npz       # keys: joints (J,3), skin (V,J), parents (J,), names (J,)
```

Mesh sequences come from the DT4D HDF5 at:

```
/home/ubuntu/data/CMapdata/AMData/mesh_animation_dataset/dt4d.hdf5
└── <animal>/<sequence>/vertices   # (T, V, 3) float32
```

`Dataset` walks `data/rigs/**/rig.npz`, derives `(animal, sequence)` from the
directory structure, and loads the matching HDF5 entry as the target.
