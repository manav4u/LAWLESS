# Comparison Results Report

## Executive summary

The experiment evaluated 3 optimizer methods over 10 generations, with a population of 6.

| Method | Status | Generations | Best fitness | Held-out score |
|---|---|---:|---:|---:|
| GA | completed | 10 | 0.33333333 | 0 |
| OpenAI-ES | completed | 10 | 0.33333333 | 0 |
| CMA-ES | completed | 10 | 0.33333333 | 0 |

## Experiment configuration

- Methods: GA, OpenAI-ES, CMA-ES
- Search seeds: `[11, 23, 37]`
- Held-out seeds: `[101, 211, 307]`
- Generations: 10
- Population: 6
- Sigma: 0.1
- Random seed: 7
- Candidate budget per method: 60
- Total candidate evaluations: 180
- Episode budget: 549

## Input provenance

- Comparison schema: `1`
- Schedule SHA-256: `c03d3341287bb9ea894366b44a9fe4bcc6ea8706f704e41e970c1cd095a52405`
- Evidence manifest SHA-256: `44c1abecc654b324a65330fd758609bd1794c0f6b8d96f174a5cac436fe0a27d`

| Evidence file | SHA-256 |
|---|---|
| `evidence_manifest.json` | `44c1abecc654b324a65330fd758609bd1794c0f6b8d96f174a5cac436fe0a27d` |
| `metrics.json` | `2478fd4e08850ed5efe42254a304c36fd45ea58a2e247e8a1204c6f1c5ab1c04` |
| `results.json` | `68a1b0cabdc7aa1c6cf8c089e081ed9de258f1146834a0ceb0874731906ee933` |
| `summary.json` | `637064d36d2b25a43243149de6bfb992142171fb5336e8eef51f0470911110a2` |

### Producer commit references

- C18: `cbefd3c0112656f301a75930a862d542e5e430bc`

## GPU validation

No GPU validation report was supplied. No CPU/CUDA equivalence or GPU performance conclusion is made.

## Limitations and interpretation

- Held-out scores are empirical results for the supplied seeds, not guarantees of generalization.
- Best fitness and held-out score are different measurements and should not be treated as interchangeable.
- Failed or incomplete methods remain in the report; missing metrics are shown as N/A.
- Runtime measurements depend on hardware, software versions, system load, and execution environment.
- GPU validation is a separate bounded validation experiment, not proof that every comparison result is GPU-equivalent.
- CUDA being skipped means GPU equivalence was not established.
- These reports do not establish statistical significance or superiority outside the measured configuration.
- Input hashes establish integrity, not authorship or trusted execution.

## Method errors

No method errors were recorded.

## Generated artifacts

- `results.csv`: one row per optimizer method.
- `heldout_scores.svg`: held-out score comparison.
- `best_fitness.svg`: best fitness comparison.
- `results_manifest.json`: SHA-256 inventory of generated outputs.
