# Cost Optimization for Azure AI Foundry + RAG

## Token Usage Reduction

### 1. Prompt Caching (50% savings)
- Azure OpenAI caches system prompts automatically
- System prompt (3000 tokens) cached for 5 minutes
- Saves ~1500 tokens per request after first call

### 2. Model Selection
- **gpt-35-turbo**: $0.0015/1K input, $0.002/1K output
- **gpt-4-turbo**: $0.01/1K input, $0.03/1K output
- **Strategy**: Use GPT-3.5 for 80% of questions, GPT-4 for final decision
- **Savings**: ~$2000/month on 10M tokens

### 3. RAG Retrieval Tuning
- Reduce top_k from 5 → 3 chunks (saves 40% retrieval tokens)
- Increase min_score threshold to 0.80 (fewer irrelevant chunks)
- Use hybrid search (keyword + vector) for better precision

### 4. Session Management
- Set max tokens per session: 10,000
- After limit, summarize conversation and start new thread
- Prevents exponentially growing context windows

### 5. Embedding Model
- Use text-embedding-3-small (1536 dims) vs ada-002
- Cost: $0.00002/1K tokens (10x cheaper than ada-002)
- Performance: Nearly identical for domain-specific retrieval

## Estimated Monthly Costs (10M tokens)

| Item | Configuration | Monthly Cost |
|------|---------------|--------------|
| GPT-4 Turbo (20% of traffic) | 2M tokens | $60 |
| GPT-3.5 Turbo (80% of traffic) | 8M tokens | $24 |
| Embeddings | text-embedding-3-small | $2 |
| Azure AI Search | Basic tier, 1GB index | $75 |
| **Total AI Costs** | | **$161/month** |

**Comparison**: Without optimization, 100% GPT-4 Turbo = $300/month
**Savings**: $139/month (46%)
