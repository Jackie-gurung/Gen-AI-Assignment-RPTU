# Scientific Conflict Identification (LLM Prompting Assignment)

Compares pairs of research-paper texts, identifies the main claim they disagree
on, and classifies the disagreement into one of six `conflict_type` categories
using an LLM (DeepSeek via the OpenAI-compatible SDK). Two prompting strategies
are run per pair: a **few-shot** prompt (`strategy1`) and a **zero-shot** prompt
(`strategy2`).

## Project structure

```
src/run_prompts.py       # main script (run this)
prompts/strategy1.txt    # few-shot prompt template
prompts/strategy2.txt    # zero-shot prompt template
data/papers/             # input texts: pair{1,2,3}_{a,b}.txt
data/gold/               # reference answers: pair{1,2,3}.json
outputs/                 # generated JSON results (created by the script)
```

## Setup

Requires Python 3.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create your `.env` from the template and add your DeepSeek key:

```bash
cp .env.example .env
# edit .env -> DEEPSEEK_API_KEY=your_actual_deepseek_api_key_here
```

## Run / reproduce the JSON outputs

Run from the **project root** (all paths are relative to the current directory):

```bash
python src/run_prompts.py
```

The script reads each paper pair from `data/papers/`, fills the prompt templates
in `prompts/`, calls the model, and writes:

```
outputs/pair1_strat1.json   outputs/pair1_strat2.json
outputs/pair2_strat1.json   outputs/pair2_strat2.json
outputs/pair3_strat1.json   outputs/pair3_strat2.json
```

Each output file has exactly three keys:

```json
{
  "conflicting_claim": "...",
  "conflict_type": "one of the six allowed types",
  "explanation": "..."
}
```

Allowed `conflict_type` values: `contradictory_results`,
`methodological_disagreement`, `replication_failure`,
`definition_scope_mismatch`, `effect_size_disagreement`, `outdated_information`.

## Notes

- `.env` holds your API key and is gitignored — never commit it.
- Generation is non-deterministic, so wording and occasionally the
  `conflict_type` will vary between runs. Compare against `data/gold/*.json`
  for the expected category rather than expecting byte-identical output.
- If `data/papers/` texts for a pair are missing, that pair is skipped with a
  message instead of failing the whole run.
