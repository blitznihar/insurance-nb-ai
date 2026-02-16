# Prompts Directory

This directory contains all prompt engineering artifacts for the Life Insurance Underwriting AI Agent.

## Files

### `system_prompt.txt`
**Main system prompt for the underwriting agent.**

Key features:
- RAG-only knowledge constraint (no hallucinations)
- Sequential interview flow (Tobacco → BMI → Diabetes → Hypertension → Medications → Alcohol → Driving → Financial)
- Error handling protocols (missing rules, contradictions, extreme risks)
- Empathetic communication style
- Strict JSON output format

**When to update:**
- New underwriting policies added
- Interview flow changes
- Error handling improvements needed
- Compliance requirements change

### `output_schema.json`
**JSON Schema for agent's final decision output.**

Validates:
- Decision (Approved/Declined/Manual Review)
- Tier (Preferred Plus → Declined)
- Premium multiplier (0.75 - 3.0)
- Top 5 risk factors with impact
- Reconsideration path
- Plain English explanation

**Used for:**
- Runtime validation of agent output
- Integration with downstream systems
- API documentation

### `few_shot_examples.json`
**Example conversations for in-context learning.**

Contains sample interactions showing:
- Proper interview flow
- Handling edge cases
- Making decisions based on retrieved rules
- Escalation scenarios

**When to add examples:**
- Agent struggles with specific scenarios
- New rule types introduced
- Need to demonstrate best practices

### `interview_policy.txt`
**Policies for conducting applicant interviews.**

Guidelines for:
- Question phrasing
- Handling sensitive information (HIPAA compliance)
- When to ask follow-up questions
- Cultural sensitivity considerations

## Usage in Agent

```python
# Load system prompt
with open('prompts/system_prompt.txt') as f:
    system_prompt = f.read()

# Load output schema for validation
with open('prompts/output_schema.json') as f:
    output_schema = json.load(f)

# Use in agent
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": applicant_question}
]

response = client.chat.completions.create(
    model="gpt-4",
    messages=messages,
    response_format={"type": "json_object"}
)

# Validate against schema
validate(response.json(), output_schema)
```

## Best Practices

1. **Version control**: Track all prompt changes in git with clear commit messages
2. **A/B testing**: Test prompt variations on evaluation dataset before deploying
3. **Documentation**: Document the reasoning behind each prompt design choice
4. **Compliance review**: Have legal team review prompts for insurance regulations
5. **Regular updates**: Review prompts quarterly as rules and best practices evolve

## Prompt Engineering Principles Used

### 1. RAG-First Design
- Explicit instruction to ONLY use retrieved context
- Escalation protocol when information is missing
- Natural citation style (not "According to section 3.1.4...")

### 2. Structured Output
- Strict JSON schema enforcement
- Clear field requirements and constraints
- Balance of structured data + human-readable explanation

### 3. Error Handling
- Specific cases documented (contradictions, missing info, extreme risks)
- Default action is escalation (fail-safe)
- No guessing or extrapolation allowed

### 4. Empathy & Communication
- Sensitive language for health topics
- Constructive framing of negative decisions
- Transparency about process

### 5. Sequential Reasoning
- One question at a time (prevents information overload)
- Logical flow matching underwriting process
- Clear transition between stages

## Testing Prompts

Use the evaluation framework to test prompt changes:

```bash
# Baseline evaluation
cd ../evaluation
./run_eval.sh

# Update system_prompt.txt with changes

# Re-run evaluation
./run_eval.sh

# Compare results
```

Key metrics to watch:
- **Faithfulness**: Ensure RAG-only constraint holds
- **Correctness**: Check if decisions are accurate
- **Relevancy**: Verify agent stays on topic

## Compliance Notes

⚠️ **Regulatory Considerations:**

1. **Non-discrimination**: Prompt ensures decisions based only on approved underwriting rules
2. **Transparency**: Required explanations for all decisions
3. **Data privacy**: Instructions to handle health information sensitively
4. **Human oversight**: Escalation to manual review for edge cases

All prompt changes should be reviewed by:
- [ ] Engineering team (technical feasibility)
- [ ] Underwriting team (domain accuracy)
- [ ] Legal team (compliance)
- [ ] Product team (user experience)

## Contact

For prompt-related questions, contact:
- Engineering: [Your team]
- Underwriting policy: [Underwriting team]
- Compliance: [Legal/Compliance team]
