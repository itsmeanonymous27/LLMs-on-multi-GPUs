import json

#evaluate middle context

data = {
  "test_metadata": {
    "test_id": "nih_eval_001",
    "target_token_depth": 1000,
    "needle_depth_percentage": 50
  },
  "prompt_structure": {
    "system_instruction":"You are a precise information retrieval assistant. Your sole task is to find a specific fact within the text provided. Do not assume, extrapolate, or use external knowledge. If the text does not explicitly contain the answer, reply exactly with: 'CRITICAL_ERROR: Information not found.'",
    "haystack_prefix":"---START OF CONTEXT ---\n",
    "haystack_filler_part_1":"The corporate infrastructure deployment requires a synergistic framework to optimize logistical touchpoints and streamline organizational bandwidth. Moving forward, the quarterly deliverables will focus heavily on holistic paradigm shifts, maximizing cross-functional asset utilization, and deep-diving into granular metrics to leverage scalable consumer touchpoints.\n Every stakeholder must proactively whiteboard disruptive ideas to incentivize out-of-the-box conceptualization, ensuring our core competencies align seamlessly with decentralized cloud architecture and hyper-local optimization matrix parameters. Upstream dependencies dictate that we pivot toward a mobile-first, agile-heavy ecosystem, minimizing overhead friction and maximizing internal operational velocity.\n",
    "needle": "The secret password for the mainframe override is CrimsonViper99.\n",
    "haystack_filler_part_2":"We must also incentivize vertical integration strategies to capture latent market demands, fostering a culture of continuous iteration and high-impact value propositions. Team leaders are requested to deep-dive into the onboarding feedback loops, utilizing machine learning algorithms to predict customer churn while maintaining strict compliance with standard administrative protocols and regional compliance guidelines across all international branches.\n",
    "haystack_suffix":"--- END OF CONTEXT ---\n",
    "evaluation_question":"Based strictly on the text provided above, answer this question as concisely as possible:\n What is the secret password for the mainframe override?"
  }
}

"[user] : Hi hello"

def generate_nih_test(tokens):
    data["test_metadata"]["target_token_depth"] = tokens
    p = data["prompt_structure"]
    
    # 1. Map target token limits to an approximate clean word budget
    total_word_budget = int(tokens * 0.55)
    
    # 2. Account for the static text chunks (approx 120 words total)
    static_word_len = len((p['system_instruction'] + p['haystack_prefix'] + p['needle'] + p['haystack_suffix'] + p['evaluation_question']).split())
    filler_word_budget = max(50, total_word_budget - static_word_len)
    
    # 3. Calculate exact character splits based on your 50% needle depth
    words_before_needle = int(filler_word_budget * 0.50)
    words_after_needle = filler_word_budget - words_before_needle
    
    # 4. Generate pure string fillers by multiplying the chunks to clear any token depth
    # Adding a trailing space ensures clean word-boundaries during the text loop
    filler_pool_1 = (p["haystack_filler_part_1"].strip() + " ") * (words_before_needle // 10 + 1)
    filler_pool_2 = (p["haystack_filler_part_2"].strip() + " ") * (words_after_needle // 10 + 1)
    
    # 5. Extract exactly the string block sizes we need by slicing word boundaries
    massive_filler_1 = " ".join(filler_pool_1.split()[:words_before_needle])
    massive_filler_2 = " ".join(filler_pool_2.split()[:words_after_needle])
    
    # 6. Build and merge clean text fragments with zero extra formatting spaces
    final_nih_prompt = (
        f"{p['system_instruction'].strip()}\n"
        f"{p['haystack_prefix'].strip()}\n"
        f"{massive_filler_1.strip()}\n"
        f"{p['needle'].strip()}\n"
        f"{massive_filler_2.strip()}\n"
        f"{p['haystack_suffix'].strip()}\n"
        f"{p['evaluation_question'].strip()}"
    )
    
    return final_nih_prompt
