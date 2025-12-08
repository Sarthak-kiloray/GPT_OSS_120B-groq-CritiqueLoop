# 🔄 GPT-OSS 120B Critique & Improvement Loop  
### Iterative Answer Refinement using Groq + OpenAI OSS Models (Gradio UI)

This project implements an automated **critique → improve → repeat** loop using the model:



**Hosted on Groq**, not OpenAI — meaning you use a **Groq API key**, while benefiting from an OSS model compatible with OpenAI’s style.

The system:
- Generates an initial answer  
- Critiques the answer  
- Produces an improved version  
- Repeats this process for N iterations  
- Returns the final refined answer  
- Displays a full improvement history  

The UI is built using **Gradio**, making it easily deployable anywhere (local, HuggingFace Spaces, Docker, or cloud).

---

## ⭐ Features

✔️ **Iterative reasoning loop** (initial answer → critique → revision)  
✔️ **Gradio interface** for simple interaction  
✔️ **Separate helper functions** for clarity and reusability  
✔️ **Supports Groq-hosted OSS models**  
✔️ **Random sample prompts button**  
✔️ **History viewer** with critiques + improved answers  
✔️ **Summary metrics** (iterations, answer length, etc.)  
✔️ Clean architecture: UI code and logic decoupled  

---

##  Working

STEP 1: Generate Initial Answer

generate_initial_answer(client, prompt)

STEP 2: Critique

critiques = critique_answer(client, prompt, current_answer)

STEP 3: Improve

revised_answer = revise_answer(client, prompt, current_answer, critiques)

STEP 4: Repeate for N iterations
