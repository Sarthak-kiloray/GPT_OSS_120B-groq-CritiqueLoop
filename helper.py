
import os
import time
import concurrent.futures as cf
from typing import List, Dict, Any

from groq import Groq, GroqError


MODEL = "openai/gpt-oss-120b"
MAX_COMPLETION_TOKENS = 1024

def _one_completion(client: Groq, messages: List[Dict[str, str]], temperature: float) -> str:
    """Single non-streaming completion with basic retries."""
    delay = 0.5
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
                top_p=1,
                stream=False,
            )
            return resp.choices[0].message.content
        except GroqError:
            if attempt == 2:
                raise
            time.sleep(delay)
            delay *= 2
            
def generate_initial_answer(client: Groq, prompt: str) -> str:
    """Generate initial answer using parallel candidates + synthesis (Pro Mode)."""
    # Generate 3 candidates in parallel
    candidates = []
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futures = [
            ex.submit(_one_completion, client, 
                     [{"role": "user", "content": prompt}], 0.9)
            for _ in range(3)
        ]
        for fut in cf.as_completed(futures):
            candidates.append(fut.result())
    
    # Synthesize candidates
    candidate_texts = []
    for i, c in enumerate(candidates):
        candidate_texts.append(f"--- Candidate {i+1} ---\n{c}")
    
    synthesis_prompt = (
        f"You are given 3 candidate answers. Synthesize them into ONE best answer, "
        f"eliminating repetition and ensuring coherence:\n\n"
        f"{chr(10).join(candidate_texts)}\n\n"
        f"Return the single best final answer."
    )
    
    return _one_completion(client, [{"role": "user", "content": synthesis_prompt}], 0.2)

def critique_answer(client: Groq, prompt: str, answer: str) -> str:

    critique_prompt = (
        f"Original question: {prompt}\n\n"
        f"Answer to critique:\n{answer}\n\n"
        f"Act as a critical reviewer. List specific flaws, missing information, "
        f"unclear explanations, or areas that need improvement. Be constructive but thorough. "
        f"Format as a bulleted list starting with '•'."
    )
    
    return _one_completion(client, [{"role": "user", "content": critique_prompt}], 0.3)

def revise_answer(client: Groq, prompt: str, original_answer: str, critiques: str) -> str:

    revision_prompt = (
        f"Original question: {prompt}\n\n"
        f"Original answer:\n{original_answer}\n\n"
        f"Critiques to address:\n{critiques}\n\n"
        f"Revise the original answer to address every critique point. "
        f"Maintain the good parts, fix the issues, and add missing information. "
        f"Return the improved answer."
    )
    
    return _one_completion(client, [{"role": "user", "content": revision_prompt}], 0.2)