import time
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rouge_score import rouge_scorer

# ============================================================
# MODEL LOADER
# ============================================================

def load_model(model_name):
    print(f"\n Loading model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    print(f" {model_name} loaded!")
    return tokenizer, model


# ============================================================
# SUMMARIZER
# ============================================================

def summarize(text, tokenizer, model, max_length=100, min_length=30):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )
    start = time.time()
    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=max_length,
        min_length=min_length,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )
    end = time.time()
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    time_taken = round(end - start, 2)
    return summary, time_taken


# ============================================================
# ROUGE SCORER
# ============================================================

def calculate_rouge(reference, hypothesis):
    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'],
        use_stemmer=True
    )
    scores = scorer.score(reference, hypothesis)
    return {
        'rouge1': round(scores['rouge1'].fmeasure * 100, 2),
        'rouge2': round(scores['rouge2'].fmeasure * 100, 2),
        'rougeL': round(scores['rougeL'].fmeasure * 100, 2),
    }


# ============================================================
# PRINT RESULTS
# ============================================================

def print_separator(char="=", length=70):
    print(char * length)

def print_results(results):
    print_separator()
    print(f"{'MODEL':<30} {'ROUGE-1':>10} {'ROUGE-2':>10} {'ROUGE-L':>10} {'TIME':>10}")
    print_separator("-")
    for r in results:
        print(
            f"{r['model']:<30} "
            f"{r['rouge1']:>10} "
            f"{r['rouge2']:>10} "
            f"{r['rougeL']:>10} "
            f"{r['time']:>9}s"
        )
    print_separator()

def announce_winner(results):
    # Winner based on ROUGE-L score
    winner = max(results, key=lambda x: x['rougeL'])
    print(f"\n WINNER based on ROUGE-L: {winner['model']}")
    print(f" ROUGE-L Score: {winner['rougeL']}")
    print_separator()


# ============================================================
# REFERENCE SUMMARY (Human written - like in Dr. Mehta's paper)
# ============================================================

reference_summary = """
True happiness comes from within and requires focusing on controllable 
factors like thoughts and actions. Through consistent mindfulness and 
gratitude practices, one can achieve emotional independence and 
shift from negativity to positivity.
"""

# ============================================================
# INPUT TEXT
# ============================================================

text = """
Happiness is not something ready-made. It comes from your own actions. 
When we feel low, we often look for external sources of happiness, but 
true happiness comes from within. A person who understands this principle 
can achieve emotional independence. The key is to focus on what you can 
control — your thoughts, your actions, and your responses to situations. 
By practicing mindfulness and gratitude daily, one can gradually shift 
their mindset from negativity to positivity. This transformation does not 
happen overnight, but with consistent effort, emotional well-being becomes 
a natural state of being.
"""

# ============================================================
# MODELS TO COMPARE
# ============================================================

models = [
    "facebook/bart-large-cnn",
    "google-t5/t5-small",
    "google/pegasus-xsum"
]

# ============================================================
# MAIN
# ============================================================

print_separator()
print("   MULTI-MODEL SUMMARIZATION COMPARISON")
print("   BART vs T5 vs Pegasus — ROUGE Evaluation")
print("   Inspired by: Vivek Mehta et al. (2025)")
print_separator()

print("\n Original Text:")
print(text)

print("\n Reference Summary (Human Written):")
print(reference_summary)

results = []

for model_name in models:
    tokenizer, model = load_model(model_name)
    summary, time_taken = summarize(text, tokenizer, model)
    scores = calculate_rouge(reference_summary, summary)

    print(f"\n Summary by {model_name}:")
    print(f" {summary}")
    print(f" Time taken: {time_taken}s")
    print(f" ROUGE Scores: {scores}")

    results.append({
        'model': model_name.split("/")[-1],
        'rouge1': scores['rouge1'],
        'rouge2': scores['rouge2'],
        'rougeL': scores['rougeL'],
        'time': time_taken,
        'summary': summary
    })

# ============================================================
# FINAL COMPARISON TABLE
# ============================================================

print("\n\n FINAL COMPARISON TABLE")
print_results(results)
announce_winner(results)