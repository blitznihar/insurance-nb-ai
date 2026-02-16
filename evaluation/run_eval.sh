#!/bin/bash
# RAG Evaluation Script for Life Insurance Underwriting Agent
# This script runs LLM-as-judge evaluation using GPT-4

set -e

echo "═══════════════════════════════════════════════════════════════"
echo "  Life Insurance Underwriting RAG Evaluation"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# Check if .env file exists
if [ -f ".env" ]; then
    echo "Loading environment variables from .env..."
    export $(cat .env | grep -v '^#' | xargs)
else
    echo "⚠️  Warning: .env file not found"
    echo "Please set the following environment variables:"
    echo "  - AZURE_OPENAI_ENDPOINT"
    echo "  - AZURE_OPENAI_KEY"
    echo "  - AZURE_SEARCH_ENDPOINT"
    echo "  - AZURE_SEARCH_KEY"
    echo ""
fi

# Validate required environment variables
if [ -z "$AZURE_OPENAI_ENDPOINT" ] || [ -z "$AZURE_OPENAI_KEY" ]; then
    echo "❌ Error: Azure OpenAI credentials not set"
    exit 1
fi

echo "✓ Environment variables loaded"
echo ""

# Create results directory if it doesn't exist
mkdir -p evaluation/results

# Generate timestamp for this run
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="evaluation/results/run_${TIMESTAMP}"
mkdir -p "$RESULTS_DIR"

echo "Results will be saved to: $RESULTS_DIR"
echo ""

# Check if test cases exist
if [ ! -f "evaluation/test_cases.jsonl" ]; then
    echo "❌ Error: test_cases.jsonl not found"
    echo "Please create evaluation/test_cases.jsonl with test cases"
    exit 1
fi

TEST_COUNT=$(wc -l < evaluation/test_cases.jsonl)
echo "Found $TEST_COUNT test cases"
echo ""

# Install required packages if needed
if ! python -c "import plotly" 2>/dev/null; then
    echo "Installing required Python packages..."
    pip install -q pandas plotly openai azure-identity numpy
    echo "✓ Packages installed"
    echo ""
fi

# Run evaluation
echo "─────────────────────────────────────────────────────────────"
echo "Starting evaluation with GPT-4 as judge..."
echo "This may take several minutes for $TEST_COUNT test cases"
echo "─────────────────────────────────────────────────────────────"
echo ""

# Run the Python evaluation script
python evaluation/eval_metrics.py \
    --test-cases evaluation/test_cases.jsonl \
    --output "$RESULTS_DIR" \
    --model gpt-4 2>&1 | tee "$RESULTS_DIR/evaluation.log"

EVAL_EXIT_CODE=$?

echo ""
echo "─────────────────────────────────────────────────────────────"

if [ $EVAL_EXIT_CODE -eq 0 ]; then
    echo "✅ Evaluation completed successfully!"
    echo ""
    echo "Results:"
    echo "  • HTML Report: $RESULTS_DIR/eval_report.html"
    echo "  • CSV Data:    $RESULTS_DIR/eval_report.csv"
    echo "  • Log File:    $RESULTS_DIR/evaluation.log"
    echo ""
    echo "Open the HTML report in your browser:"
    echo "  open $RESULTS_DIR/eval_report.html"
    echo ""
    
    # Display summary if CSV exists
    if [ -f "$RESULTS_DIR/eval_report.csv" ]; then
        echo "Quick Summary:"
        python -c "
import pandas as pd
df = pd.read_csv('$RESULTS_DIR/eval_report.csv')
print(f'Average Correctness:       {df[\"correctness\"].mean():.2%}')
print(f'Average Faithfulness:      {df[\"faithfulness\"].mean():.2%}')
print(f'Average Relevancy:         {df[\"relevancy\"].mean():.2%}')
print(f'Average Context Precision: {df[\"context_precision\"].mean():.2%}')
print(f'Overall Average:           {df[\"average_score\"].mean():.2%}')
print(f'\nTests with score < 0.6:    {len(df[df[\"average_score\"] < 0.6])} / {len(df)}')
        " 2>/dev/null || echo "(Install pandas to see summary)"
    fi
else
    echo "❌ Evaluation failed with exit code $EVAL_EXIT_CODE"
    echo "Check the log file for details: $RESULTS_DIR/evaluation.log"
    exit $EVAL_EXIT_CODE
fi

echo ""
echo "═══════════════════════════════════════════════════════════════"