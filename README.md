# Life Insurance Underwriting AI Agent

An intelligent RAG-powered (Retrieval-Augmented Generation) AI agent for life insurance underwriting that conducts applicant interviews and makes tier/premium decisions based on official rule book guidelines.

## 🎯 Overview

This system leverages:
- **Azure AI Search** for hybrid semantic search over underwriting rules
- **GPT-4** for conversational interviews and decision-making
- **RAG architecture** to ensure all decisions are grounded in official policy
- **LLM-as-Judge evaluation** framework for quality assurance

### Key Features

✅ **RAG-Only Knowledge** - Never hallucinates rules, only uses retrieved context from official rule book  
✅ **Sequential Interviews** - Structured flow: Tobacco → BMI → Diabetes → Hypertension → Medications → Alcohol → Driving → Financial  
✅ **Strict JSON Output** - Validated decision format with tier, multiplier, risk factors, and explanation  
✅ **Empathetic Communication** - Sensitive handling of health information  
✅ **Automatic Escalation** - Smart escalation to manual underwriting when needed  
✅ **Comprehensive Evaluation** - 4-metric LLM-as-judge framework

## 📁 Project Structure

```
insurance-nb-ai/
├── README.md                          # This file
├── .env.example                       # Environment variables template
├── ai-config.yaml                     # Main AI configuration
│
├── prompts/                           # Prompt engineering artifacts
│   ├── README.md                      # Prompts documentation
│   ├── system_prompt.txt              # Main agent system prompt ⭐
│   ├── output_schema.json             # JSON schema for decisions ⭐
│   ├── few_shot_examples.json         # Example conversations
│   └── interview_policy.txt           # Interview conduct guidelines
│
├── rag/                               # RAG indexing and retrieval configuration
│   ├── index_config.yaml              # Azure AI Search configuration ⭐
│   ├── embedding_config.yaml          # OpenAI embedding settings ⭐
│   ├── chunking_strategy.md           # Semantic chunking documentation
│   └── cost_optimization.md           # Cost optimization strategies
│
├── evaluation/                        # LLM-as-judge evaluation framework
│   ├── README.md                      # Evaluation documentation
│   ├── eval_metrics.py                # RAGEvaluator class ⭐
│   ├── run_eval.sh                    # Evaluation execution script ⭐
│   ├── test_cases.jsonl               # Test cases (ground truth)
│   └── results/                       # Evaluation results & reports
│
├── rules/                             # Underwriting rule book
│   └── current/
│       └── Life_Insurance_Underwriting_Rule_Framework.pdf
│
└── src/                               # Source code
    └── services/
        └── content_safety_service.py  # Azure Content Safety integration
```

⭐ = Files created/updated in this implementation

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.9+
- Azure OpenAI account with GPT-4 and text-embedding-3-small deployments
- Azure AI Search service
- Life insurance underwriting rules PDF

### 2. Installation

```bash
# Clone repository
git clone <repository-url>
cd insurance-nb-ai

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
nano .env  # Add your Azure credentials
```

### 3. Configure Azure AI Search

```bash
# Edit RAG configuration
nano rag/index_config.yaml

# Update with your Azure Search service details:
# - service_name
# - index_name
# - Embedding model deployment
```

### 4. Index the Rule Book

```bash
# Run indexing script (to be implemented)
python scripts/index_rules.py \
    --pdf rules/current/Life_Insurance_Underwriting_Rule_Framework.pdf \
    --config rag/index_config.yaml
```

### 5. Test the Agent

```bash
# Interactive test
python src/agent.py --interactive

# Or run evaluation
cd evaluation
./run_eval.sh
```

## 🧠 How It Works

### Architecture Flow

```
┌─────────────────┐
│  Applicant      │
│  Questions      │
└────────┬────────┘
         │
         v
┌─────────────────────────────────────────┐
│  AI Agent (GPT-4)                       │
│  - System Prompt (RAG-only constraint)  │
│  - Sequential Interview Logic           │
│  - Error Handling & Escalation          │
└────────┬────────────────────────────────┘
         │
         v
┌─────────────────────────────────────────┐
│  Azure AI Search (Hybrid)               │
│  - Retrieve top 5 relevant rule chunks  │
│  - 70% vector + 30% keyword search      │
│  - Cross-encoder reranking              │
└────────┬────────────────────────────────┘
         │
         v
┌─────────────────────────────────────────┐
│  Rule Book (Chunked & Embedded)         │
│  - 512 token semantic chunks            │
│  - text-embedding-3-small (1536 dim)    │
│  - Metadata: section, rule_type, tier   │
└─────────────────────────────────────────┘
         │
         v
┌─────────────────────────────────────────┐
│  Decision Output (JSON)                 │
│  - Decision: Approved/Declined/Manual   │
│  - Tier: Preferred Plus → Declined      │
│  - Premium multiplier: 0.75 - 3.0       │
│  - Top 5 risk factors                   │
│  - Reconsideration path                 │
│  - Explanation (2-3 sentences)          │
└─────────────────────────────────────────┘
```

### Interview Flow

The agent conducts a structured interview:

1. **Tobacco Use** - Current status, quit date if applicable
2. **BMI** - Height/weight for BMI calculation
3. **Diabetes** - Type, HbA1c levels, medication compliance
4. **Hypertension** - Blood pressure readings, medication
5. **Medications** - Current prescriptions
6. **Alcohol** - Weekly consumption
7. **Driving Record** - DUIs, violations in past 5 years
8. **Financial** - Coverage amount, annual income

After collecting all information, the agent:
1. Retrieves relevant rules from RAG system
2. Analyzes applicant against rules
3. Determines tier and premium multiplier
4. Outputs structured JSON decision

## 📊 Evaluation Framework

The system includes a comprehensive LLM-as-judge evaluation framework with 4 metrics:

### Metrics

| Metric | Description | What It Measures |
|--------|-------------|------------------|
| **Correctness** | Does the answer match expected answer? | Factual accuracy |
| **Faithfulness** | Is answer grounded in retrieved context? | Hallucination detection ⚠️ |
| **Relevancy** | Does answer address the question? | On-topic responses |
| **Context Precision** | Quality of retrieved chunks | RAG retrieval effectiveness |

### Running Evaluation

```bash
cd evaluation
./run_eval.sh
```

This will:
1. Load test cases from `test_cases.jsonl`
2. Run agent on each question
3. Use GPT-4 to score each metric
4. Generate HTML report with visualizations
5. Save results to `results/run_TIMESTAMP/`

**Cost**: ~$0.01-0.02 per test case (GPT-4 API calls)

See [evaluation/README.md](evaluation/README.md) for detailed documentation.

## 🔧 Configuration

### System Prompt Customization

Edit [prompts/system_prompt.txt](prompts/system_prompt.txt) to:
- Modify interview flow
- Adjust communication style
- Update error handling logic
- Change escalation criteria

### RAG Tuning

Edit [rag/index_config.yaml](rag/index_config.yaml) to adjust:
- **Chunking**: `chunk_size`, `chunk_overlap`, `strategy`
- **Search weights**: `keyword_weight` vs `vector_weight`
- **Retrieval**: `top_k`, `min_score`
- **Reranking**: `enabled`, `model`

### Output Schema

Edit [prompts/output_schema.json](prompts/output_schema.json) to modify decision output structure.

## 📈 Performance Optimization

### Cost Optimization

See [rag/cost_optimization.md](rag/cost_optimization.md) for strategies:
- Embedding caching (90-day TTL)
- Batch processing (16 chunks at a time)
- Query result caching (1-hour TTL)
- Efficient chunking to minimize index size

### Expected Costs

**Indexing** (one-time):
- 100,000 tokens @ $0.02/1M tokens = **$0.002**

**Per Query**:
- Embedding: ~100 tokens = $0.000002
- GPT-4: ~2,000 tokens = $0.06
- Azure AI Search: ~$0.001

**Total per applicant**: ~$0.06

## 🔒 Security & Compliance

### Data Privacy
- Health information handled according to HIPAA guidelines
- No persistent storage of applicant data without consent
- Audit logging for all decisions

### Bias Mitigation
- Decisions based only on approved underwriting rules
- No demographic factors unless explicitly allowed by rules
- Regular fairness audits recommended

### Human Oversight
- Manual review for edge cases
- Escalation for contradictory rules
- Expert underwriter review of Rated/Declined decisions

## 🧪 Testing

### Unit Tests
```bash
pytest tests/
```

### Integration Tests
```bash
pytest tests/integration/
```

### Evaluation Suite
```bash
cd evaluation
./run_eval.sh
```

### Adding Test Cases

Edit `evaluation/test_cases.jsonl`:
```jsonl
{"question": "What tier for BMI 28 non-smoker?", "expected_answer": "Standard Plus", "rule_section": "BMI"}
```

## 📚 Documentation

- [Prompts README](prompts/README.md) - Prompt engineering documentation
- [Evaluation README](evaluation/README.md) - Evaluation framework guide
- [RAG Cost Optimization](rag/cost_optimization.md) - Cost reduction strategies
- [Chunking Strategy](rag/chunking_strategy.md) - Semantic chunking details

## 🛠️ Development

### Adding New Rule Categories

1. Update PDF in `rules/current/`
2. Re-index with `scripts/index_rules.py`
3. Update system prompt to include new category in interview flow
4. Add test cases to `evaluation/test_cases.jsonl`
5. Run evaluation to validate

### Improving Accuracy

1. Run evaluation: `cd evaluation && ./run_eval.sh`
2. Identify low-scoring test cases in HTML report
3. Analyze failure modes:
   - Low **faithfulness** → Strengthen RAG-only constraint in prompt
   - Low **correctness** → Check if rules are being retrieved (context precision)
   - Low **context precision** → Adjust chunking or search parameters
4. Make changes and re-evaluate

## 📊 Monitoring & Analytics

### Key Metrics to Track

- **Escalation Rate**: % of cases sent to manual review
- **Average Response Time**: End-to-end latency
- **User Satisfaction**: Post-decision surveys
- **Decision Accuracy**: Compare agent vs human underwriter decisions
- **Cost per Application**: Track Azure usage

### Recommended Dashboards

- Azure Application Insights for latency/errors
- Custom dashboard for underwriting metrics
- Weekly evaluation runs to track quality

## 🤝 Contributing

1. Create feature branch from `main`
2. Make changes
3. Run evaluation suite to ensure no regressions
4. Submit PR with evaluation results

## 📄 License

[Your License Here]

## 📞 Support

For questions or issues:
- Technical: [Engineering team contact]
- Underwriting policy: [Underwriting team contact]
- Compliance: [Legal/Compliance team contact]

---

**Built with ❤️ for accurate, empathetic, and compliant life insurance underwriting**
