# shakespeare modernization

compare bart-base fine-tuning on raw and filtered alignments with three-shot llama 3.1 8b instruct, gemma 2 9b instruct and a copy baseline. `EXPERIMENT.md` records the original evaluation plan and the december 6 extension. all reported experiments run locally on an apple m1 pro with 16 gb memory.

## reproduce

use python 3.13 on apple silicon. allow roughly 15 gb of disk for dependencies, downloaded models and two trained checkpoints. mlx runs the 4-bit llama and gemma models locally, one at a time.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python src/prepare.py
python src/train.py --name bart_raw --train train --steps 1000 --seed 266
python src/train.py --name bart_filtered --train train_filtered --steps 1000 --seed 266
python src/predict.py --model bart_raw --overwrite
python src/predict.py --model bart_filtered --overwrite
python src/predict.py --model llama --split dev --limit 8 --overwrite
python src/predict.py --model llama --overwrite
python src/predict.py --model gemma --split dev --limit 8 --overwrite
python src/predict.py --model gemma --overwrite
python src/evaluate.py
python src/figures.py
python src/build_report.py
```

training chooses checkpoints using macbeth validation loss. both bart runs use the same 1000-update budget. generation uses the same 600 test pairs for every system. `evaluate.py` fits the style classifier using training data, checks it on validation data and computes metrics plus paired confidence intervals.

the commands above replace saved results with a fresh run. without `--overwrite`, prediction files resume when existing rows are complete and their settings and checkpoint hashes match. training starts from the pinned base model each time. numerical differences can occur across hardware or library versions.

## files

- `src/`: data preparation, training, generation and evaluation
- `data/manifest.json`: source revision, file sizes and checksums
- `prompts.json`: fixed training-example ids shared by llama and gemma
- `results/`: split ids, data audits, training logs, predictions and measured scores
- `models/`: local trained checkpoints, excluded from git
- `report.pdf`: final paper exported from the reviewed google doc
- `report.md`: matching paper source; `build_report.py` renders it with local formatting
- `figures/`: plots from the saved measurements

raw data and processed references stay outside git. `prepare.py` retrieves the pinned source files. prediction rows contain corpus ids, so references can be joined locally without republishing the corpus. model revisions and all experiment settings are saved with the results.

## broader data check

download the [folger marlowe spoken-text archive](https://emed.folger.edu/sites/default/files/EMED-MarloweCorpus-SpokenText.zip) into `data/raw/broader/marlowe-spoken.zip`, then run:

```sh
python src/audit_broader.py data/raw/broader/marlowe-spoken.zip
```

`results/broader_data_audit.json` records seven plays and 109,702 word tokens. the archive has regularized spelling but no paired modern-English references, so it is excluded from training and scoring. source texts remain outside git. see folger's [edition notes](https://emed.folger.edu/featured-plays) and [terms](https://emed.folger.edu/content/terms-of-use).

## sources

data: [xu et al. shakespeare corpus](https://github.com/cocoxu/Shakespeare), revision `ced63d473620e0f301ff87fbe14bdd99d5d9b2c4`.

models: [bart-base](https://huggingface.co/facebook/bart-base), [llama 3.1 8b instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and its [mlx 4-bit conversion](https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit), [gemma 2 9b instruct](https://huggingface.co/google/gemma-2-9b-it) and its [mlx 4-bit conversion](https://huggingface.co/mlx-community/gemma-2-9b-it-4bit), [minilm](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [mpnet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2).

implementations: [transformers](https://github.com/huggingface/transformers), [mlx-lm](https://github.com/ml-explore/mlx-lm), [sentence-transformers](https://github.com/huggingface/sentence-transformers), [sacrebleu](https://github.com/mjpost/sacrebleu), [scikit-learn](https://github.com/scikit-learn/scikit-learn), [pytorch](https://github.com/pytorch/pytorch).

the report contains the research references and explains the contribution, model choices and metric limitations.
