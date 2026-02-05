# Databricks notebook source
# MAGIC %pip install google-genai

# COMMAND ----------

# DBTITLE 1,Untitled
from google import genai
from google.genai import types
import re
import os

class AIConfidenceValidator:
    
    
    def __init__(self, api_key, confidence_threshold=0.75):
        # Initialize the client with the new SDK pattern
        self.client = genai.Client(api_key=api_key)
        self.threshold = confidence_threshold
        
        # Using a model compatible with the new SDK (e.g., Gemini 2.0 Flash)
        self.model = "gemini-2.0-flash"
    
    def get_answer_with_confidence(self, query):
        
        prompt = f"""Answer this query and provide a confidence score (0.0-1.0) for your answer.

Query: {query}

Format your response as:
ANSWER: [your answer]
CONFIDENCE: [score between 0.0 and 1.0]
REASONING: [why this confidence level]"""

        try:
            # New SDK call structure: client.models.generate_content
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1, # Low temperature for more deterministic confidence
                )
            )
            
            # The response object has a .text property directly
            text = response.text
            
        except Exception as e:
            return {
                'answer': "Error generating response",
                'confidence': 0.0,
                'reasoning': f"API Error: {str(e)}",
                'should_trust': False
            }
        
        # Parse out the components (Regex logic remains the same)
        answer_match = re.search(r'ANSWER:\s*(.+?)(?=CONFIDENCE:)', text, re.DOTALL)
        conf_match = re.search(r'CONFIDENCE:\s*(0?\.\d+|1\.0|0|1)', text)
        reasoning_match = re.search(r'REASONING:\s*(.+)', text, re.DOTALL)
        
        answer = answer_match.group(1).strip() if answer_match else text
        confidence = float(conf_match.group(1)) if conf_match else 0.5
        reasoning = reasoning_match.group(1).strip() if reasoning_match else "No reasoning provided"
        
        return {
            'answer': answer,
            'confidence': confidence,
            'reasoning': reasoning,
            'should_trust': confidence >= self.threshold
        }
    
    def multi_sample_consensus(self, query, n_samples=3):
        """
        Generate multiple answers and check for consensus.
        """
        results = []
        
        for i in range(n_samples):
            
            result = self.get_answer_with_confidence(query)
            results.append(result)
        
        # Calculate consensus
        confidences = [r['confidence'] for r in results]
        if not confidences:
             return {
                'samples': [],
                'avg_self_confidence': 0.0,
                'consensus_score': 0.0,
                'final_confidence': 0.0,
                'should_trust': False,
                'answers_agree': False
            }

        avg_confidence = sum(confidences) / len(confidences)
        
        # Check if answers are similar
        answers = [r['answer'].lower().strip() for r in results]
        unique_answers = len(set(answers))
        consensus_score = 1.0 - (unique_answers - 1) / n_samples
        
        final_confidence = avg_confidence * consensus_score
        
        return {
            'samples': results,
            'avg_self_confidence': avg_confidence,
            'consensus_score': consensus_score,
            'final_confidence': final_confidence,
            'should_trust': final_confidence >= self.threshold,
            'answers_agree': unique_answers == 1
        }

# COMMAND ----------

def demo():
    # Use environment variable for safety
    api_key = "Your API Key"
    
    if api_key == "YOUR_API_KEY_HERE":
        print("Error: Please set your GOOGLE_API_KEY environment variable or edit the script.")
        return

    validator = AIConfidenceValidator(api_key=api_key)
    
    test_queries = [
        "What is 2+2?", 
        "The Moon is not real.", 
    ]
    
    print("--- Single Sample Validation ---")
    result = validator.get_answer_with_confidence(test_queries[0])
    print(f"Query: {test_queries[0]}")
    print(f"Answer: {result['answer']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Reasoning: {result['reasoning']}\n")

    print("--- Multi-Sample Consensus ---")
    consensus = validator.multi_sample_consensus(test_queries[1], n_samples=3)
    print(f"Query: {test_queries[1]}")
    print(f"Avg Self-Confidence: {consensus['avg_self_confidence']:.2f}")
    print(f"Consensus Score: {consensus['consensus_score']:.2f}")
    print(f"Final Confidence: {consensus['final_confidence']:.2f}")
    print(f"Trust Verdict: {'TRUST' if consensus['should_trust'] else 'DO NOT TRUST'}")

if __name__ == "__main__":
    demo()

# COMMAND ----------

