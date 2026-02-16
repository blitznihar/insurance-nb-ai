"""
Example: Using the Life Insurance Underwriting RAG Agent

This script demonstrates how to use the underwriting agent with the RAG system.
"""

import os
import json
from openai import AzureOpenAI
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential

# Load environment variables
from dotenv import load_dotenv
load_dotenv()


class UnderwritingAgent:
    """Life Insurance Underwriting AI Agent with RAG"""
    
    def __init__(self):
        # Initialize Azure OpenAI client
        self.openai_client = AzureOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_KEY"),
            api_version="2024-02-01"
        )
        
        # Initialize Azure AI Search client
        self.search_client = SearchClient(
            endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
            index_name=os.getenv("AZURE_SEARCH_INDEX_NAME"),
            credential=AzureKeyCredential(os.getenv("AZURE_SEARCH_KEY"))
        )
        
        # Load system prompt
        with open("prompts/system_prompt.txt", "r") as f:
            self.system_prompt = f.read()
        
        # Conversation history
        self.messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        
        # Last retrieved context (for evaluation)
        self.last_retrieved_context = ""
    
    def retrieve_context(self, query: str, top_k: int = 5) -> str:
        """
        Retrieve relevant chunks from Azure AI Search using hybrid search
        
        Args:
            query: User's question or summary of collected info
            top_k: Number of chunks to retrieve
            
        Returns:
            Combined text from top chunks
        """
        # Perform hybrid search (vector + keyword)
        results = self.search_client.search(
            search_text=query,
            select=["content", "section", "rule_type", "page_number"],
            top=top_k,
            query_type="semantic",
            semantic_configuration_name="underwriting-semantic-config"
        )
        
        # Combine retrieved chunks
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"[Chunk {i} - {result['section']} - Page {result['page_number']}]\n"
                f"{result['content']}\n"
            )
        
        self.last_retrieved_context = "\n".join(context_parts)
        return self.last_retrieved_context
    
    def get_last_retrieved_context(self) -> str:
        """Get the last retrieved context (useful for evaluation)"""
        return self.last_retrieved_context
    
    def ask(self, user_message: str) -> str:
        """
        Send a message to the agent and get response
        
        Args:
            user_message: Applicant's message
            
        Returns:
            Agent's response
        """
        # Add user message to conversation
        self.messages.append({"role": "user", "content": user_message})
        
        # Determine if we need to retrieve context
        # (You could use more sophisticated logic here to decide when to retrieve)
        if self._should_retrieve_context():
            query = self._create_retrieval_query()
            context = self.retrieve_context(query)
            
            # Inject context into conversation
            context_message = f"Retrieved context from rule book:\n\n{context}"
            self.messages.append({"role": "system", "content": context_message})
        
        # Get response from GPT-4
        response = self.openai_client.chat.completions.create(
            model="gpt-4",
            messages=self.messages,
            temperature=0.7,
            max_tokens=1000
        )
        
        assistant_message = response.choices[0].message.content
        
        # Add to conversation history
        self.messages.append({"role": "assistant", "content": assistant_message})
        
        return assistant_message
    
    def _should_retrieve_context(self) -> bool:
        """
        Determine if we should retrieve context for this turn
        Simple heuristic: retrieve after every user message
        More sophisticated: analyze if user provided new risk factor info
        """
        return True
    
    def _create_retrieval_query(self) -> str:
        """
        Create optimized query for retrieving relevant rules
        Extracts key risk factors from conversation
        """
        # Simple approach: use last user message
        # Better approach: extract structured info (BMI, tobacco status, etc.)
        last_user_msg = next(
            (m["content"] for m in reversed(self.messages) if m["role"] == "user"),
            ""
        )
        return last_user_msg
    
    def get_final_decision(self) -> dict:
        """
        Extract final JSON decision from conversation
        
        Returns:
            Parsed JSON decision or None if not ready
        """
        # Look for JSON in last assistant message
        last_assistant_msg = next(
            (m["content"] for m in reversed(self.messages) if m["role"] == "assistant"),
            ""
        )
        
        try:
            # Try to find JSON in the message
            import re
            json_match = re.search(r'```json\n(.*?)\n```', last_assistant_msg, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(1))
            
            # Try parsing entire message as JSON
            return json.loads(last_assistant_msg)
        except:
            return None


def example_interactive_session():
    """
    Example: Interactive conversation with the agent
    """
    print("=== Life Insurance Underwriting Agent ===\n")
    
    agent = UnderwritingAgent()
    
    # Start conversation
    response = agent.ask("Hi, I'd like to apply for life insurance.")
    print(f"Agent: {response}\n")
    
    # Answer questions
    test_responses = [
        "No, I've never used tobacco.",
        "I'm 5'10\" and weigh 180 pounds.",
        "No diabetes.",
        "My blood pressure is normal, around 120/80.",
        "I only take a daily vitamin.",
        "I have about 2-3 drinks per week.",
        "No DUIs or violations.",
        "I'm applying for $500,000 coverage and my annual income is $100,000."
    ]
    
    for user_response in test_responses:
        print(f"You: {user_response}")
        response = agent.ask(user_response)
        print(f"Agent: {response}\n")
    
    # Get final decision
    decision = agent.get_final_decision()
    if decision:
        print("\n=== Final Decision ===")
        print(json.dumps(decision, indent=2))


def example_batch_evaluation():
    """
    Example: Running agent on test cases for evaluation
    """
    from evaluation.eval_metrics import RAGEvaluator
    
    # Create agent runner function for evaluator
    def agent_runner(question: str) -> tuple[str, str]:
        """Run agent on a question and return (answer, context)"""
        agent = UnderwritingAgent()
        answer = agent.ask(question)
        context = agent.get_last_retrieved_context()
        return answer, context
    
    # Initialize evaluator
    openai_client = AzureOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_KEY"),
        api_version="2024-02-01"
    )
    
    evaluator = RAGEvaluator(openai_client, model="gpt-4")
    
    # Run evaluation
    print("Running evaluation on test cases...")
    df_results = evaluator.run_evaluation(
        test_cases_file="evaluation/test_cases.jsonl",
        agent_runner_func=agent_runner
    )
    
    # Generate report
    evaluator.generate_html_report(df_results)
    print("Evaluation complete! Check evaluation/results/ for HTML report.")


def example_api_endpoint():
    """
    Example: Using agent in a FastAPI endpoint
    """
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    
    app = FastAPI()
    
    # Store active sessions (in production, use Redis or similar)
    sessions = {}
    
    class Message(BaseModel):
        session_id: str
        message: str
    
    class DecisionResponse(BaseModel):
        decision: str
        tier: str
        premium_multiplier: float
        explanation: str
    
    @app.post("/chat")
    async def chat(msg: Message):
        """Send message to agent"""
        # Get or create session
        if msg.session_id not in sessions:
            sessions[msg.session_id] = UnderwritingAgent()
        
        agent = sessions[msg.session_id]
        response = agent.ask(msg.message)
        
        return {"response": response}
    
    @app.get("/decision/{session_id}")
    async def get_decision(session_id: str):
        """Get final decision for session"""
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        
        agent = sessions[session_id]
        decision = agent.get_final_decision()
        
        if not decision:
            raise HTTPException(status_code=400, detail="Decision not ready yet")
        
        return decision
    
    return app


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        example_interactive_session()
    elif len(sys.argv) > 1 and sys.argv[1] == "--evaluate":
        example_batch_evaluation()
    else:
        print("Usage:")
        print("  python example_usage.py --interactive   # Run interactive demo")
        print("  python example_usage.py --evaluate      # Run evaluation")
        print("")
        print("Or import UnderwritingAgent class in your code")
