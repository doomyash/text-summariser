from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")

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

print("Original Text:")
print(text)
print("\n" + "="*50)
print("\nGenerating Summary...")

inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
summary_ids = model.generate(inputs["input_ids"], max_length=60, min_length=20)
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

print("\nGenerated Summary:")
print(summary)