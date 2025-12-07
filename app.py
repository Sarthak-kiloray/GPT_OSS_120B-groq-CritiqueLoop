import os
import time
import concurrent.futures as cf
from typing import List, Dict, Any
from helper import generate_initial_answer,critique_answer,revise_answer
from groq import Groq, GroqError
import gradio as gr


SAMPLE_PROMPTS = [
    "Explain how dependency ingestion is achieved in Python.",
    "What is the future of LLM models, where do they lack?",
    "How would you optimize a slow database query?",
    "Explain the some common reoccuring patterns in data structures and algorithms.",
]


def format_history_markdown(results: Dict[str, Any]) -> str:
    """Convert iterations into a single markdown string for display."""
    lines: list[str] = []

    for i, iteration in enumerate(results["iterations"]):
        if iteration["type"] == "initial":
            lines.append("### 🚀 Initial Answer")
            lines.append(iteration["answer"])
        else:
            lines.append(f"### 🔍 Iteration {i}")
            if iteration["critiques"]:
                lines.append("**Critiques:**")
                lines.append(str(iteration["critiques"]))
            lines.append("**Improved Answer:**")
            lines.append(iteration["answer"])

        if i < len(results["iterations"]) - 1:
            lines.append("---")

    return "\n\n".join(lines)



def critique_improvement_loop(
    prompt: str,
    max_iterations: int = 2,
    groq_api_key: str | None = "None"
) -> Dict[str, Any]:
    """Main function implementing the critique and improvement loop.
    This version is UI-agnostic (no Streamlit / Gradio calls inside)."""
    client = Groq(api_key=groq_api_key) if groq_api_key else Groq()

    results: Dict[str, Any] = {
        "iterations": [],
        "final_answer": "",
        "total_iterations": 0,
    }

    # Generate initial answer
    initial_answer = generate_initial_answer(client, prompt)
    results["iterations"].append(
        {
            "type": "initial",
            "answer": initial_answer,
            "critiques": None,
        }
    )

    current_answer = initial_answer

    # Improvement loop
    for iteration in range(max_iterations):
        critiques = critique_answer(client, prompt, current_answer)
        revised_answer = revise_answer(client, prompt, current_answer, critiques)

        results["iterations"].append(
            {
                "type": "improvement",
                "answer": revised_answer,
                "critiques": critiques,
            }
        )

        current_answer = revised_answer

    results["final_answer"] = current_answer
    results["total_iterations"] = len(results["iterations"])
    return results

def run_critique_loop(
    prompt: str,
    api_key: str,
    max_iterations: int,
) -> tuple[str, str, int, int, int]:
    """Wrapper used by Gradio: returns UI-friendly values."""
    prompt = (prompt or "").strip()
    if not prompt:
        return (
            "⚠️ Please enter a prompt.",
            "",
            0,
            max_iterations,
            0,
        )

    try:
        results = critique_improvement_loop(
            prompt=prompt,
            max_iterations=max_iterations,
            groq_api_key=api_key or None,
        )
    except Exception as e:
        # Basic error surfacing for the UI
        return (
            f"❌ Error: {e}",
            "",
            0,
            max_iterations,
            0,
        )

    final_answer = results["final_answer"]
    history_md = format_history_markdown(results)
    total_iterations = results["total_iterations"]
    final_len = len(final_answer or "")

    return final_answer, history_md, total_iterations, max_iterations, final_len


def random_prompt():
    import random

    return random.choice(SAMPLE_PROMPTS)

def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Critique & Improvement Loop") as demo:
        gr.Markdown("# 🔄 Critique & Improvement Loop")
        gr.Markdown(
            "Generate high-quality answers through iterative critique "
            "and improvement using GPT-OSS (via Groq)."
        )

        with gr.Row():
            with gr.Column(scale=1):
                api_key = gr.Textbox(
                    label="Groq API Key",
                    value=os.getenv("GROQ_API_KEY", ""),
                    type="password",
                    placeholder="Optional: leave blank to use default Groq client config.",
                )
                max_iterations = gr.Slider(
                    label="Max Improvement Iterations",
                    minimum=1,
                    maximum=3,
                    value=2,
                    step=1,
                )
                gr.Markdown(
                    "_Each iteration adds critique + revision steps for higher quality._"
                )

            with gr.Column(scale=2):
                prompt = gr.Textbox(
                    label="Your prompt",
                    placeholder="Ask me anything…",
                    lines=7,
                )

                with gr.Row():
                    random_btn = gr.Button("🔄 Random Sample Prompt")
                    generate_btn = gr.Button("🚀 Start Critique Loop", variant="primary")

        # Outputs
        final_answer = gr.Markdown(label="🎯 Final Answer")

        with gr.Accordion("📋 Show Improvement History", open=False):
            history_md = gr.Markdown()

        with gr.Row():
            total_iterations = gr.Number(label="Total Iterations", interactive=False)
            improvement_rounds = gr.Number(label="Improvement Rounds", interactive=False)
            final_len = gr.Number(label="Final Answer Length (chars)", interactive=False)

        # Wiring callbacks
        random_btn.click(
            fn=random_prompt,
            inputs=None,
            outputs=prompt,
        )

        generate_btn.click(
            fn=run_critique_loop,
            inputs=[prompt, api_key, max_iterations],
            outputs=[
                final_answer,
                history_md,
                total_iterations,
                improvement_rounds,
                final_len,
            ],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    # You can change share=True if you want a public Gradio link
    demo.launch()
