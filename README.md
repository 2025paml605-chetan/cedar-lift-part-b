# Part B versioned prompt registry

This individual project evaluates maintenance spare-parts purchasing for the simulated Cedar Lift Services. The workflow covers intake, quote selection, approval routing, and receipt reconciliation. All 24 hand-labeled cases use synthetic data. [PDF report](report.pdf) · [Editable Word report](Chetan_Member2_report_PartB.docx) · [Purchasing policy](POLICY.md) · [Data statement](data/DATA_STATEMENT.md)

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

The tokenizer downloads the public `o200k_harmony` encoding on its first run. The four original policy texts total **4,325 tokens** using this gpt-oss-20b tokenizer. The baseline count covers policy text and examples. [gpt-oss tokenizer reference](https://openai.com/index/introducing-gpt-oss/)

## Run the open-weight comparison

Open the Colab evaluation notebook and select a GPU runtime. In VS Code, use **Select Kernel → Colab → New Colab Server** and select a GPU. Right-click `part_b_colab_source.zip` in Explorer and select **Upload to Colab** before running the notebook. After the final cell, use the Colab **Contents** panel to download `/content/part_b_live_evidence.zip`. In the browser, you can use the first cell's upload picker. [Notebook](notebooks/Part_B_Evaluation.ipynb) · [Google's VS Code guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)

The notebook installs Ollama inside Colab and runs one open-weight model at a time. It records placement and quantization and packages the live JSON, CSV, and PDF. If a run fails, set `MODELS_TO_RUN` in the evaluation cell to the failed model names and rerun it in the same session. [Qwen2.5 model tag](https://ollama.com/library/qwen2.5:3b) · [DeepSeek-R1 model tag](https://ollama.com/library/deepseek-r1:1.5b) · [gpt-oss-20b model tag](https://ollama.com/library/gpt-oss:20b)

To recreate the notebook upload ZIP from a Git checkout, run `git archive --format=zip --prefix=part_b_chetan/ --output=part_b_colab_source.zip HEAD`.

For the command-line workflow, start the Ollama server and pull the three model tags.

```bash
ollama pull qwen2.5:3b
ollama pull deepseek-r1:1.5b
ollama pull gpt-oss:20b
```

Run the full evaluation with one command.

```bash
python evaluate.py --model all --prompt-version both --usd-per-hour 1.00
```

The 1.00 USD rate is an illustrative runtime scenario. Set your own rate for the measured run. The estimate applies that rate to summed request latency, including repair calls. Provider token counts and GPU placement are recorded when available. The full schedule is 24 baseline cases and six revised quote cases per model, with up to one repair request on each invalid output. Both quote versions use the same six cases, adapter, settings, and output schema.

Each case records first-pass and post-repair schema validity, exact decision match, field-level F1, latency, tokens, and repair outcomes. New runs write to `eval/generated/`. The verified Colab outputs and three per-model summary CSVs are versioned in `eval/results/`.

## Produce the submission PDF

```bash
python docs/build_report.py --require-complete
```

The command rebuilds `report.pdf` from the evidence in `eval/results/`. For a newly evaluated run, pass `--results-dir eval/generated`. The builder checks the fixture, model profile and prompt hashes before rendering. [Migration plan](MIGRATION_PLAN.md)

## Individual submission

Submit the separate Git repository or its source ZIP and the PDF at the repository root. Sections 4.6 and 4.7 of the assignment set an eight-page maximum and require the Anchor, Apply, Analyse and Reflect headings. The model results are from Colab. The data statement and report disclose synthetic data and AI assistance.
