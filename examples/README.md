# Examples

`mcharness` is a general-purpose, zero-dependency Python harness for five-wall LLM benchmark isolation, host-side OpenAI-compatible interception, DUA/egress enforcement, and reproducible provenance.

## 1. Generic Quickstart (Any Project)

See [`quickstart_generic.py`](quickstart_generic.py) for a self-contained, keyless script showing how any evaluation or agent repo can use `mcharness` without coupling to a specific benchmark:

```bash
python3 examples/quickstart_generic.py
```

Or run any command directly from the CLI:

```bash
mcharness run --tier synthetic --backend subprocess --meta-out work/meta.json -- \
  python3 -c "print('isolated benchmark run')"
```

## 2. Full Worked Example: `criticaldata/judgemaxxing`

See [`judgemaxxing/README.md`](judgemaxxing/README.md) for the complete production clinical benchmark integration (11 registered arms, MIT ORCD SLURM `.sbatch` generation, H5b covert-logprob shadow runner, and dedicated arm runbooks under [`docs/arms/`](../docs/arms/)).
