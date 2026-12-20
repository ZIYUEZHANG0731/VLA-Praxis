# Compare policies on paired trials

Use Python 3.10 or later. The built-in example compares two invented policies against the same baseline. Each policy is scored on the same four starts, with two trials per start.

```sh
python3 -I -S -B replication/paired.py --demo
```

## Use your own results

Place one comparison in each CSV outside the checkout. Each row contains the outcomes of both policies for a shared task, start and repeat. Use a unique key per row and the same repeat IDs for every start. A success is 1 and a failure is 0.

```csv
task,start,repeat,baseline,candidate
pick,A,0,0,1
pick,B,0,1,1
```

Run the first command for a single comparison. To adjust for multiple comparisons, decide which hypotheses belong together before inspecting the results. Pass one `--csv` per comparison in the same command.

```sh
python3 -I -S -B replication/paired.py --csv "$FIRST"
python3 -I -S -B replication/paired.py --csv "$FIRST" --csv "$SECOND"
```

## Read the output

- The difference is the candidate success rate minus the baseline rate in percentage points.
- Repeats stay together. The two-sided sign-flip test uses the sum of paired differences for each task and starting state.
- For several comparisons, the script reports both the raw p-value and the Holm-adjusted p-value in input order. The correction applies to the specified family of tests.
- The 95% intervals describe individual comparisons. They use the exact discrete bootstrap distribution for resampling starts within each task, conditional on the observed tasks and fitted policies. This does not measure variability across training seeds. Endpoints can differ from a finite resampling run.

Enumeration is intended for small panels. The original trial records are outside this repository.
