# News category training phase

The `Model/` folder contains the supervised training stage. It expects the reviewed,
English-only, 13-cluster CSV as input and excludes cluster 6 while preparing
the training splits. The source CSV is never modified.

## Structure

```text
./
  Preprocessing/split.py      # prepare stratified train/val/test CSVs
  Train-Test_Data/            # generated train.csv, val.csv, test.csv, summary.json
  Model/config.json           # paths and DeBERTa training settings
  Model/dataset.py            # CSV loading and tokenization
  Model/model.py              # DeBERTa model and label mapping
  Model/train.py              # fine-tuning and checkpoint selection
  Model/eval.py               # evaluation metrics and error analysis
  Model/test.py               # held-out test evaluation
  Model/main.py               # command-line entry point and prediction
  Model_Result/checkpoint/    # generated Trainer checkpoints
  Model_Result/best_model/    # generated best model and tokenizer
  requirements.txt
```

## Setup and commands

Use Python 3.10+ and install `Model/requirements.txt` in a new virtual environment.
The training machine needs sufficient GPU memory and disk space for DeBERTa
weights, optimizer states, and checkpoints. Edit `Model/config.json` to point
to the source CSV if its location changes.

Run these commands from the project root:

```powershell
python -m Model.main split
python -m Model.main train
python -m Model.main test
python -m Model.main predict --title "Example headline" --summary "Example summary."
```

The split command removes cluster 6, discards empty inputs, deduplicates by
normalized title, and makes stratified 80/10/10 splits with a fixed seed.
`Train-Test_Data/summary.json` records the source, counts, and label mapping.
Only the training and validation splits are used while tuning. The test split
is read by the separate test command after training.

The labels are cluster-level pseudo labels, not independently verified ground
truth for each article. Review ambiguous rows before treating test metrics as
real-world category accuracy. The source file was previously filtered for
non-English articles; this phase does not re-detect language.

The project document specifies a `best_model.pt` file. This implementation
stores a Hugging Face `best_model/` directory instead, which includes the
weights, configuration, label mapping, and tokenizer needed for prediction.
