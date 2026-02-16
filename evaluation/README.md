# RAG Evaluation Framework

This directory contains the evaluation framework for the Life Insurance Underwriting AI Agent using **LLM-as-Judge** methodology with GPT-4.

## Overview

The evaluation system measures four key metrics:

1. **Answer Correctness** (0-1): Does the generated answer match the expected answer?
2. **Faithfulness** (0-1): Is the answer grounded in retrieved context? (Hallucination detection)
3. **Answer Relevancy** (0-1): Does the answer address the question asked?
4. **Context Precision** (0-1): Quality of retrieved chunks from RAG system

## Quick Start

### 1. Set up environment

```bash
# Copy the example environment file
cp ../.env.example ../.env

# Edit .env with your Azure credentials
nano ../.env
```

### 2. Run evaluation

```bash
# Make script executable
chmod +x run_eval.sh

# Run evaluation
./run_eval.sh
```

### 3. View results

Results are saved to `evaluation/results/run_TIMESTAMP/`:
- `eval_report.html` - Interactive HTML report with visualizations
- `eval_report.csv` - Raw data for further analysis
- `evaluation.log` - Execution log

Open the HTML report:
```bash
open evaluation/results/run_LATEST/eval_report.html
```

## Test Cases Format

Test cases are stored in `test_cases.jsonl` (JSON Lines format). Each line is a JSON object:

```jsonl
{
  "question": "What tier does a non-smoker with BMI 26.5 qualify for?",
  "expected_answer": "Standard Plus",
  "expected_multiplier": 1.00,
  "rule_section": "BMI Pricing"
}
```

### Required fields:
- `question`: The user's question to the agent
- `expected_answer`: Ground truth answer
- `expected_multiplier` (optional): Expected premium multiplier
- `rule_section`: Which section of rules this tests

### Adding test cases:

1. Add a new line to `test_cases.jsonl`:
```bash
echo '{"question": "Your question?", "expected_answer": "Expected answer", "rule_section": "Rule Category"}' >> test_cases.jsonl
```

2. Or edit the file directly in your text editor

## Using the Evaluator Programmatically

```python
from azure.identity import DefaultAzureCredential
from openai import AzureOpenAI
from evaluation.eval_metrics import RAGEvaluator

# Initialize Azure OpenAI
client = AzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    api_version="2024-02-01"
)

# Create evaluator
evaluator = RAGEvaluator(client, model="gpt-4")

# Run evaluation
df = evaluator.run_evaluation(
    test_cases_file="evaluation/test_cases.jsonl",
    agent_runner_func=your_agent_function  # Optional
)

# Generate report
evaluator.generate_html_report(df, output_path="evaluation/results/custom_report.html")
```

## Interpreting Results

### Score Ranges
- **0.8 - 1.0**: Excellent ✅
- **0.6 - 0.8**: Good 👍
- **0.4 - 0.6**: Needs improvement ⚠️
- **0.0 - 0.4**: Poor ❌

### Key Metrics

**Correctness**: Factual accuracy of the answer
- Low scores indicate the agent is providing incorrect information
- Check if RAG is retrieving the right rules

**Faithfulness**: Hallucination detection
- Low scores mean the agent is making up information not in retrieved context
- **Critical for insurance underwriting** - hallucinated rules are dangerous
- If low, review system prompt to emphasize RAG-only responses

**Relevancy**: Is the answer on-topic?
- Low scores indicate the agent is going off on tangents
- May need to refine system prompt or question understanding

**Context Precision**: RAG retrieval quality
- Low scores mean the wrong chunks are being retrieved
- Review chunking strategy, embedding model, or search parameters
- Check `rag/index_config.yaml` settings

## Cost Estimation

Using GPT-4 as judge:
- ~4 API calls per test case (one for each metric)
- ~500 tokens per evaluation call
- Cost: ~$0.01 - $0.02 per test case

For 100 test cases: **$1-2 total**

## Best Practices

1. **Start small**: Run evaluation on 5-10 test cases first to validate setup
2. **Diverse test cases**: Cover all rule sections (BMI, Tobacco, Diabetes, etc.)
3. **Edge cases**: Include boundary conditions and complex scenarios
4. **Update regularly**: Add new test cases when bugs are found
5. **Baseline tracking**: Save reports to track improvements over time

## Troubleshooting

### "No module named 'plotly'"
```bash
pip install pandas plotly openai azure-identity numpy
```

### "AZURE_OPENAI_ENDPOINT not set"
Make sure `.env` file exists and is loaded:
```bash
source ../.env  # If running manually
```

### Agent returns "NOT_PROVIDED"
You need to integrate your actual agent. Modify `eval_metrics.py`:
```python
# Replace placeholder with your agent
generated_answer, retrieved_context = your_agent_runner(case["question"])
```

## File Structure

```
evaluation/
├── README.md              # This file
├── eval_metrics.py        # Main evaluation code
├── run_eval.sh           # Bash script to run evaluation
├── test_cases.jsonl      # Test cases (one JSON per line)
└── results/              # Output directory
    └── run_TIMESTAMP/    # Results for each run
        ├── eval_report.html
        ├── eval_report.csv
        └── evaluation.log
```

## Next Steps

1. ✅ Set up Azure credentials in `.env`
2. ✅ Review test cases in `test_cases.jsonl`
3. ✅ Run your first evaluation with `./run_eval.sh`
4. ✅ Open HTML report and analyze results
5. ✅ Iterate: improve system based on low scores, re-evaluate

For questions or issues, refer to the main project README.
