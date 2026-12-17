# Task-fitting a ternary LLM in 22 minutes without labels: a small measurement

A general ternary checkpoint of Qwen3-1.7B (CAT-Q) plus a 22-minute layer-wise fit on 1,163 unlabelled
sentences keeps about 99.2% of a fine-tuned full-precision teacher's accuracy on SST-2 (93.46 / 93.35 vs
94.15, two runs; 95% sampling interval about ±1.7 points, and an exact paired test finds no significant
loss, p = 0.41 and 0.31). This is a measurement, not a new method.

**Report (5 pages): [paper/paper.pdf](paper/paper.pdf)** — method, results table, limitations, references.

## Reproduce

```
bash run.sh selftest   # CPU, about 2 minutes, checks that everything runs
bash run.sh trial      # GPU, a few minutes
bash run.sh run1       # full run, fit seed 1
bash run.sh run2       # full run, fit seed 2
```

Hardware used: one NVIDIA A40 (48 GB) rented at about $0.60 per hour; a full run takes about 1.5 hours
(about $1). The script downloads Qwen/Qwen3-1.7B, the SST-2 data and
`IntelLabsChina/CAT-Q/qwen3-1.7b/Qwen3-1.7B-catq-q2_0.gguf` from Hugging Face.

## Files

| File | Role |
|---|---|
| `35_x.py` | The experiment: GGUF reader for CAT-Q, ternary layer with group scales, evaluation, report |
| `22_bitdistill.py` | Ternary linear layer, layer-wise fit (`block_fit`), data loading |
| `27_m.py`, `29_o.py`, `33_t.py`, `19_contract_demo.py` | Helpers imported by the above (settings, error measurement, model loading) |
| `results/run2/` | Full log, JSON and trial log of run 2 |
| `results/run1/notes_ru.txt` | Numbers of run 1 copied from the live log |

License: MIT (see LICENSE).

Code comments and log messages are in Russian. Glossary for the logs: «учитель» teacher, «подгонка» fit,
«до подгонки / после подгонки» before / after the fit, «совпадает с учителем» agreement with the teacher,
«ошибка слоя» layer error, «шум» sampling noise, «пик памяти» peak memory.

The files contain code for other experiments from the same project; only the path described above was
used for the numbers here.
