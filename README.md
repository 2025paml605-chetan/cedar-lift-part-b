# Part B versioned prompt registry

This individual project evaluates maintenance spare-parts purchasing for the simulated Cedar Lift Services. The workflow covers intake, quote selection, approval routing, and receipt reconciliation. All 24 hand-labeled cases use synthetic data. [Purchasing policy](POLICY.md) · [Data statement](DATA_STATEMENT.md)

## Verify the project

Run these commands from the Part B repository root with Python 3.10 or newer.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python evaluate.py --check
python token_count.py
python -m unittest discover -s tests -v
```

The tokenizer needs the cl100k_base encoding on its first run. The four original policy texts total 4,355 tokens. Schema JSON, adapters, and the duplicate text in the revised quotation prompt are excluded from the baseline total.

## Run the open-weight comparison

Open the Colab evaluation notebook, select a GPU runtime, and upload `part_b_colab_source.zip` in the first code cell. The notebook installs Ollama inside Colab and pulls the three open-weight tags below. It runs model families sequentially and packages the live JSON, CSV, and PDF together. gpt-oss-20b is the largest model and requires substantial memory. Placement and quantization are logged from the runtime. If a run fails, set `MODELS_TO_RUN` in the evaluation cell to the failed model names and rerun that cell in the same session. [Notebook](notebooks/Part_B_Evaluation.ipynb) · [Qwen2.5 model tag](https://ollama.com/library/qwen2.5:3b) · [DeepSeek-R1 model tag](https://ollama.com/library/deepseek-r1:1.5b) · [gpt-oss-20b model tag](https://ollama.com/library/gpt-oss:20b)

To recreate the notebook upload ZIP from a Git checkout, run `git archive --format=zip --prefix=part_b_chetan/ --output=part_b_colab_source.zip HEAD`.

With an Ollama server and the models already installed, the same run is available from one command.

```bash
python evaluate.py --model all --prompt-version both --usd-per-hour 1.00
```

The 1.00 USD rate is an illustrative runtime scenario. Set your own rate for the measured run. The estimate applies that rate to summed request latency, including repair calls. Provider token counts and GPU placement are recorded when available. The full schedule is 24 baseline cases and six revised quote cases per model, with up to one repair request on each invalid output. Both quote versions use the same six cases, adapter, settings, and output schema.

Each case records first-pass and post-repair schema validity, exact decision match, field-level F1, latency, tokens, and whether a validated response followed a repair. Runtime failures are reported as incomplete evidence. The report includes labeled error examples chosen from live results and separates schema errors, reasoning-tag leakage, and valid but wrong decisions.

## Produce the submission PDF

```bash
python docs/build_report.py --require-complete --output docs/Part_B_Report.pdf
```

For a draft before the model runs, omit `--require-complete`. The draft lists completed local checks and clearly marks live measurements as pending. The PDF is generated from the evidence files and stays within the eight-page limit. [Migration plan](MIGRATION_PLAN.md)

Keep the source in the individual Part B repository. Runtime evidence goes under `eval/results/`; review the JSON and CSV you intend to include as submission evidence before publishing it.
