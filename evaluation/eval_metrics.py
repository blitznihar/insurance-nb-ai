"""
RAG Evaluation Framework using LLM-as-Judge for Life Insurance Underwriting Agent
"""

import json
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from openai import AzureOpenAI
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


@dataclass
class EvalResult:
    """Single evaluation result"""
    question: str
    generated_answer: str
    expected_answer: str
    retrieved_context: str
    correctness: float
    faithfulness: float
    relevancy: float
    context_precision: float
    rule_section: str


class RAGEvaluator:
    """Evaluate RAG system using LLM-as-judge with GPT-4"""
    
    def __init__(self, azure_openai_client: AzureOpenAI, model: str = "gpt-4"):
        """
        Initialize evaluator with Azure OpenAI client
        
        Args:
            azure_openai_client: Configured AzureOpenAI client
            model: Model to use for judging (default: gpt-4)
        """
        self.client = azure_openai_client
        self.model = model
        self.temperature = 0  # Zero temperature for consistent scoring
    
    def evaluate_answer_correctness(
        self, 
        question: str, 
        generated: str, 
        expected: str
    ) -> float:
        """
        Score 0-1: Does generated answer match expected answer?
        
        Evaluates semantic equivalence, factual accuracy, and completeness.
        """
        prompt = f"""You are an expert evaluator for a life insurance underwriting AI system.

Question: {question}

Expected Answer: {expected}

Generated Answer: {generated}

Evaluate the correctness of the generated answer compared to the expected answer.

Scoring Guidelines:
- 1.0: Completely correct - contains all key information from expected answer, factually accurate
- 0.8: Mostly correct - contains most key information, minor details missing
- 0.6: Partially correct - contains some key information but missing important details
- 0.4: Minimally correct - correct general direction but lacks specifics
- 0.2: Mostly incorrect - significant factual errors or missing critical information
- 0.0: Completely incorrect or irrelevant

Consider:
- Factual accuracy (tiers, multipliers, thresholds)
- Completeness (all key points covered)
- Semantic equivalence (same meaning even if worded differently)

Return ONLY a single numeric score between 0.0 and 1.0 (e.g., 0.85)"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature
        )
        
        try:
            score_text = response.choices[0].message.content.strip()
            # Extract first number found
            import re
            match = re.search(r'0?\.\d+|1\.0+|0', score_text)
            if match:
                score = float(match.group())
                return max(0.0, min(1.0, score))  # Clamp to [0, 1]
            return 0.0
        except Exception as e:
            print(f"Error parsing correctness score: {e}")
            return 0.0
    
    def evaluate_faithfulness(
        self, 
        answer: str, 
        retrieved_context: str
    ) -> float:
        """
        Score 0-1: Is answer grounded in retrieved context? (Hallucination detection)
        
        Checks if every claim in the answer is supported by the retrieved context.
        """
        prompt = f"""You are an expert evaluator checking for hallucinations in RAG systems.

Retrieved Context (from official rule book):
{retrieved_context}

Generated Answer:
{answer}

Evaluate faithfulness: Are ALL statements in the answer supported by the retrieved context?

Scoring Guidelines:
- 1.0: Perfect faithfulness - every statement is directly supported by context
- 0.8: Mostly faithful - minor extrapolations that are reasonable
- 0.6: Partially faithful - some unsupported claims but core facts are grounded
- 0.4: Questionable - significant claims not found in context
- 0.2: Mostly unfaithful - contains multiple hallucinated facts
- 0.0: Completely unfaithful - answer contradicts or invents information not in context

Critical: In insurance underwriting, hallucinated rules are dangerous. Be strict.

Return ONLY a single numeric score between 0.0 and 1.0"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature
        )
        
        try:
            score_text = response.choices[0].message.content.strip()
            import re
            match = re.search(r'0?\.\d+|1\.0+|0', score_text)
            if match:
                score = float(match.group())
                return max(0.0, min(1.0, score))
            return 0.0
        except Exception as e:
            print(f"Error parsing faithfulness score: {e}")
            return 0.0
    
    def evaluate_answer_relevancy(
        self, 
        question: str, 
        answer: str
    ) -> float:
        """
        Score 0-1: Does the answer actually address the question asked?
        
        Checks if the response is on-topic and answers what was asked.
        """
        prompt = f"""You are an expert evaluator for question-answer relevancy.

Question: {question}

Answer: {answer}

Evaluate relevancy: Does the answer actually address the question?

Scoring Guidelines:
- 1.0: Perfectly relevant - directly answers the question
- 0.8: Mostly relevant - answers the question with minor tangents
- 0.6: Partially relevant - addresses some aspects but misses key points
- 0.4: Minimally relevant - touches on topic but doesn't answer the question
- 0.2: Barely relevant - vaguely related but doesn't answer
- 0.0: Irrelevant - answer is off-topic or doesn't address question

Return ONLY a single numeric score between 0.0 and 1.0"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature
        )
        
        try:
            score_text = response.choices[0].message.content.strip()
            import re
            match = re.search(r'0?\.\d+|1\.0+|0', score_text)
            if match:
                score = float(match.group())
                return max(0.0, min(1.0, score))
            return 0.0
        except Exception as e:
            print(f"Error parsing relevancy score: {e}")
            return 0.0
    
    def evaluate_context_precision(
        self, 
        question: str, 
        retrieved_context: str,
        expected_answer: Optional[str] = None
    ) -> float:
        """
        Score 0-1: Quality of retrieved chunks - are they relevant and sufficient?
        
        Evaluates whether the RAG system retrieved the right information.
        """
        prompt = f"""You are an expert evaluator for RAG retrieval quality.

Question: {question}

Retrieved Context (top 5 chunks from rule book):
{retrieved_context}

{f'Expected Answer (for reference): {expected_answer}' if expected_answer else ''}

Evaluate context precision: Did the RAG system retrieve relevant, high-quality chunks?

Scoring Guidelines:
- 1.0: Perfect retrieval - all chunks highly relevant, contains all needed info
- 0.8: Good retrieval - most chunks relevant, sufficient info to answer
- 0.6: Acceptable retrieval - some relevant chunks but also noise or missing info
- 0.4: Poor retrieval - mostly irrelevant chunks or insufficient information
- 0.2: Very poor - chunks are off-topic or contradictory
- 0.0: Failed - no relevant information retrieved

Consider:
- Relevance of each chunk to the question
- Coverage (is all necessary information present?)
- Noise (are there irrelevant chunks?)
- Consistency (do chunks contradict each other?)

Return ONLY a single numeric score between 0.0 and 1.0"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature
        )
        
        try:
            score_text = response.choices[0].message.content.strip()
            import re
            match = re.search(r'0?\.\d+|1\.0+|0', score_text)
            if match:
                score = float(match.group())
                return max(0.0, min(1.0, score))
            return 0.0
        except Exception as e:
            print(f"Error parsing context precision score: {e}")
            return 0.0
    
    def evaluate_single_case(
        self,
        question: str,
        generated_answer: str,
        expected_answer: str,
        retrieved_context: str,
        rule_section: str
    ) -> EvalResult:
        """
        Run all 4 evaluation metrics on a single test case
        """
        print(f"Evaluating: {question[:80]}...")
        
        correctness = self.evaluate_answer_correctness(
            question, generated_answer, expected_answer
        )
        
        faithfulness = self.evaluate_faithfulness(
            generated_answer, retrieved_context
        )
        
        relevancy = self.evaluate_answer_relevancy(
            question, generated_answer
        )
        
        context_precision = self.evaluate_context_precision(
            question, retrieved_context, expected_answer
        )
        
        return EvalResult(
            question=question,
            generated_answer=generated_answer,
            expected_answer=expected_answer,
            retrieved_context=retrieved_context,
            correctness=correctness,
            faithfulness=faithfulness,
            relevancy=relevancy,
            context_precision=context_precision,
            rule_section=rule_section
        )
    
    def run_evaluation(
        self, 
        test_cases_file: str,
        agent_runner_func = None
    ) -> pd.DataFrame:
        """
        Run evaluation on all test cases from JSONL file
        
        Args:
            test_cases_file: Path to JSONL file with test cases
            agent_runner_func: Function that takes a question and returns (answer, context)
                              If None, you must provide generated answers separately
        
        Returns:
            DataFrame with per-question scores and aggregate metrics
        """
        # Load test cases
        test_cases = []
        with open(test_cases_file, 'r') as f:
            for line in f:
                if line.strip():
                    test_cases.append(json.loads(line))
        
        print(f"Loaded {len(test_cases)} test cases")
        
        results = []
        
        for i, case in enumerate(test_cases, 1):
            print(f"\n[{i}/{len(test_cases)}] Processing test case...")
            
            # Get generated answer and retrieved context
            if agent_runner_func:
                generated_answer, retrieved_context = agent_runner_func(case["question"])
            else:
                # Placeholder - you would integrate with your actual agent
                generated_answer = case.get("generated_answer", "NOT_PROVIDED")
                retrieved_context = case.get("retrieved_context", "NOT_PROVIDED")
            
            # Evaluate
            eval_result = self.evaluate_single_case(
                question=case["question"],
                generated_answer=generated_answer,
                expected_answer=case["expected_answer"],
                retrieved_context=retrieved_context,
                rule_section=case["rule_section"]
            )
            
            results.append({
                "question": eval_result.question,
                "rule_section": eval_result.rule_section,
                "correctness": eval_result.correctness,
                "faithfulness": eval_result.faithfulness,
                "relevancy": eval_result.relevancy,
                "context_precision": eval_result.context_precision,
                "average_score": np.mean([
                    eval_result.correctness,
                    eval_result.faithfulness,
                    eval_result.relevancy,
                    eval_result.context_precision
                ]),
                "generated_answer": eval_result.generated_answer,
                "expected_answer": eval_result.expected_answer
            })
        
        df = pd.DataFrame(results)
        
        # Add aggregate metrics
        print("\n" + "="*60)
        print("AGGREGATE METRICS")
        print("="*60)
        print(f"Average Correctness:       {df['correctness'].mean():.3f}")
        print(f"Average Faithfulness:      {df['faithfulness'].mean():.3f}")
        print(f"Average Relevancy:         {df['relevancy'].mean():.3f}")
        print(f"Average Context Precision: {df['context_precision'].mean():.3f}")
        print(f"Overall Average:           {df['average_score'].mean():.3f}")
        print("="*60)
        
        return df
    
    def generate_html_report(
        self, 
        df: pd.DataFrame, 
        output_path: str = "evaluation/results/eval_report.html"
    ):
        """
        Generate comprehensive HTML report with visualizations
        
        Args:
            df: DataFrame from run_evaluation()
            output_path: Where to save HTML report
        """
        # Create visualizations
        
        # 1. Overall metrics bar chart
        metrics = ['correctness', 'faithfulness', 'relevancy', 'context_precision']
        avg_scores = [df[m].mean() for m in metrics]
        
        fig1 = go.Figure(data=[
            go.Bar(
                x=['Answer Correctness', 'Faithfulness<br>(No Hallucination)', 
                   'Answer Relevancy', 'Context Precision'],
                y=avg_scores,
                marker_color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'],
                text=[f'{s:.2%}' for s in avg_scores],
                textposition='auto',
            )
        ])
        fig1.update_layout(
            title='RAG Evaluation Metrics - Aggregate Scores',
            yaxis_title='Score (0-1)',
            yaxis=dict(range=[0, 1]),
            height=400
        )
        
        # 2. Score distribution by rule section
        fig2 = px.box(
            df, 
            x='rule_section', 
            y='average_score',
            title='Score Distribution by Rule Section',
            labels={'average_score': 'Average Score', 'rule_section': 'Rule Section'}
        )
        fig2.update_layout(height=400)
        
        # 3. Metric correlation heatmap
        corr_matrix = df[metrics].corr()
        fig3 = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=['Correctness', 'Faithfulness', 'Relevancy', 'Context Precision'],
            y=['Correctness', 'Faithfulness', 'Relevancy', 'Context Precision'],
            colorscale='RdBu',
            zmid=0
        ))
        fig3.update_layout(
            title='Metric Correlation Matrix',
            height=400
        )
        
        # 4. Per-question scores
        df_sorted = df.sort_values('average_score')
        fig4 = go.Figure()
        
        for metric, color in zip(metrics, ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']):
            fig4.add_trace(go.Bar(
                name=metric.replace('_', ' ').title(),
                x=df_sorted.index,
                y=df_sorted[metric],
                marker_color=color
            ))
        
        fig4.update_layout(
            title='Per-Question Scores (sorted by average)',
            xaxis_title='Test Case Index',
            yaxis_title='Score',
            barmode='group',
            height=500
        )
        
        # Generate HTML
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>RAG Evaluation Report - Life Insurance Underwriting Agent</title>
    <meta charset="utf-8">
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            margin: 0;
            padding: 20px;
            background: #f5f5f5;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            padding: 40px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2E86AB;
            border-bottom: 3px solid #2E86AB;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #444;
            margin-top: 40px;
        }}
        .summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }}
        .metric-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
        }}
        .metric-card h3 {{
            margin: 0 0 10px 0;
            font-size: 14px;
            opacity: 0.9;
        }}
        .metric-card .value {{
            font-size: 32px;
            font-weight: bold;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            font-size: 14px;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #2E86AB;
            color: white;
        }}
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        .chart {{
            margin: 30px 0;
        }}
        .timestamp {{
            color: #666;
            font-size: 14px;
        }}
        .score-good {{ color: #28a745; font-weight: bold; }}
        .score-medium {{ color: #ffc107; font-weight: bold; }}
        .score-poor {{ color: #dc3545; font-weight: bold; }}
    </style>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
</head>
<body>
    <div class="container">
        <h1>🔍 RAG Evaluation Report</h1>
        <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p><strong>Test Cases:</strong> {len(df)} | <strong>Model:</strong> {self.model}</p>
        
        <div class="summary">
            <div class="metric-card">
                <h3>Answer Correctness</h3>
                <div class="value">{df['correctness'].mean():.1%}</div>
            </div>
            <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                <h3>Faithfulness</h3>
                <div class="value">{df['faithfulness'].mean():.1%}</div>
            </div>
            <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
                <h3>Answer Relevancy</h3>
                <div class="value">{df['relevancy'].mean():.1%}</div>
            </div>
            <div class="metric-card" style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);">
                <h3>Context Precision</h3>
                <div class="value">{df['context_precision'].mean():.1%}</div>
            </div>
        </div>
        
        <h2>📊 Visualizations</h2>
        
        <div class="chart" id="chart1"></div>
        <div class="chart" id="chart2"></div>
        <div class="chart" id="chart3"></div>
        <div class="chart" id="chart4"></div>
        
        <h2>📋 Detailed Results</h2>
        
        <table>
            <thead>
                <tr>
                    <th>#</th>
                    <th>Question</th>
                    <th>Rule Section</th>
                    <th>Correctness</th>
                    <th>Faithfulness</th>
                    <th>Relevancy</th>
                    <th>Context Precision</th>
                    <th>Average</th>
                </tr>
            </thead>
            <tbody>
"""
        
        for idx, row in df.iterrows():
            def score_class(score):
                if score >= 0.8:
                    return 'score-good'
                elif score >= 0.6:
                    return 'score-medium'
                return 'score-poor'
            
            html_content += f"""
                <tr>
                    <td>{idx + 1}</td>
                    <td>{row['question'][:100]}...</td>
                    <td>{row['rule_section']}</td>
                    <td class="{score_class(row['correctness'])}">{row['correctness']:.2f}</td>
                    <td class="{score_class(row['faithfulness'])}">{row['faithfulness']:.2f}</td>
                    <td class="{score_class(row['relevancy'])}">{row['relevancy']:.2f}</td>
                    <td class="{score_class(row['context_precision'])}">{row['context_precision']:.2f}</td>
                    <td class="{score_class(row['average_score'])}">{row['average_score']:.2f}</td>
                </tr>
"""
        
        html_content += f"""
            </tbody>
        </table>
        
        <h2>💡 Insights & Recommendations</h2>
        <ul>
            <li><strong>Lowest Performing Metric:</strong> {metrics[np.argmin(avg_scores)].replace('_', ' ').title()} ({min(avg_scores):.1%})</li>
            <li><strong>Highest Performing Metric:</strong> {metrics[np.argmax(avg_scores)].replace('_', ' ').title()} ({max(avg_scores):.1%})</li>
            <li><strong>Tests Below 0.6:</strong> {len(df[df['average_score'] < 0.6])} out of {len(df)}</li>
        </ul>
    </div>
    
    <script>
        var chart1 = {fig1.to_json()};
        Plotly.newPlot('chart1', chart1.data, chart1.layout);
        
        var chart2 = {fig2.to_json()};
        Plotly.newPlot('chart2', chart2.data, chart2.layout);
        
        var chart3 = {fig3.to_json()};
        Plotly.newPlot('chart3', chart3.data, chart3.layout);
        
        var chart4 = {fig4.to_json()};
        Plotly.newPlot('chart4', chart4.data, chart4.layout);
    </script>
</body>
</html>
"""
        
        # Save HTML report
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        print(f"\n✅ HTML report saved to: {output_path}")
        
        # Also save CSV
        csv_path = output_path.replace('.html', '.csv')
        df.to_csv(csv_path, index=False)
        print(f"✅ CSV results saved to: {csv_path}")


# Example usage
if __name__ == "__main__":
    from azure.identity import DefaultAzureCredential
    from openai import AzureOpenAI
    
    # Initialize Azure OpenAI client
    client = AzureOpenAI(
        azure_endpoint="https://YOUR_RESOURCE.openai.azure.com/",
        api_key="YOUR_API_KEY",  # Or use DefaultAzureCredential()
        api_version="2024-02-01"
    )
    
    # Initialize evaluator
    evaluator = RAGEvaluator(client, model="gpt-4")
    
    # Run evaluation
    df_results = evaluator.run_evaluation(
        test_cases_file="evaluation/test_cases.jsonl"
        # agent_runner_func=your_agent_function  # Optional: provide your agent runner
    )
    
    # Generate HTML report
    evaluator.generate_html_report(df_results)