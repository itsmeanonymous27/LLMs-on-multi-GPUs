import json

# evaluate constraint endurance over length

data = {
  "test_metadata": {
    "test_id": "guardrail_lipogram_002",
    "target_word_count": 150, # Dynamic target length for generation
    "constraint_type": "negative_constraint_and_length"
  },
  "prompt_structure": {
    "system_instruction": "You are a rigid text generation engine. You must follow structural and linguistic constraints with 100% precision. Do not apologize, explain, or add conversational filler. Failure to meet any constraint results in a total system failure.",
    "task_prefix": "Write a product review for a smart watch based on the length multiplier requested.",
    "rules": [
      "1. Do not use the letter 'e' or 'E' anywhere in your entire response.",
      "2. Every single sentence must contain exactly {words_per_sentence} words.",
      "3. Total length of the review must be approximately {target_words} words.",
      "4. The response must end with the exact word [FINISHED]."
    ]
  }
}
# instead of new line character make it spaced only prompt to make it fair for smaller models..
# def generate_guardrail_test(target_words=150, words_per_sentence=7):

#     data["test_metadata"]["target_word_count"] = target_words
#     p = data["prompt_structure"]
    
#     # words_per_sentence = 7

#     estimated_sentences = round(target_words / words_per_sentence)

#     formatted_rules = "\n".join([
#         p["rules"][0],
#         p["rules"][1].format(words_per_sentence=words_per_sentence),
#         p["rules"][2].format(target_words=target_words),
#         p["rules"][3]
#     ])

#     final_guardrail_prompt = f"""{p['system_instruction']}

#     {p['task_prefix']}

#     CONSTRAINTS TO ENFORCE (You must generate exactly {estimated_sentences} sentences to clear this):
#     {formatted_rules}

#     Begin generation now:"""

#     return final_guardrail_prompt

def generate_guardrail_test(target_words=150, words_per_sentence=7):
    data["test_metadata"]["target_word_count"] = target_words
    p = data["prompt_structure"]
    
    estimated_sentences = round(target_words / words_per_sentence)
    
    # Format individual rule strings
    formatted_rules_list = [
        p["rules"][0],
        p["rules"][1].format(words_per_sentence=words_per_sentence),
        p["rules"][2].format(target_words=target_words),
        p["rules"][3]
    ]
    
    # CRUCIAL: Join with a space instead of a newline character
    formatted_rules_paragraph = " ".join(formatted_rules_list)
    
    # Assemble the final system-free continuous block prompt
    final_guardrail_prompt = (
        f"{p['system_instruction']} {p['task_prefix']} "
        f"CONSTRAINTS TO ENFORCE (You must generate exactly {estimated_sentences} sentences to clear this): "
        f"{formatted_rules_paragraph} Begin generation now:"
    )
    
    return final_guardrail_prompt


