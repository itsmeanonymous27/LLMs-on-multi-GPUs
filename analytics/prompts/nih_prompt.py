import json

#evaluate middle context

data = {
  "test_metadata": {
    "test_id": "nih_eval_001",
    "target_token_depth": 1000,
    "needle_depth_percentage": 50
  },
  "prompt_structure": {
    "system_instruction": "You are a precise information retrieval assistant. Your sole task is to find a specific fact within the text provided. Do not assume, extrapolate, or use external knowledge. If the text does not explicitly contain the answer, reply exactly with: 'CRITICAL_ERROR: Information not found.'",
    "haystack_prefix": "---START OF CONTEXT ---\n",
    "haystack_filler_part_1": "The corporate infrastructure deployment requires a synergistic framework to optimize logistical touchpoints and streamline organizational bandwidth. Moving forward, the quarterly deliverables will focus heavily on holistic paradigm shifts, maximizing cross-functional asset utilization, and deep-diving into granular metrics to leverage scalable consumer touchpoints.\n Every stakeholder must proactively whiteboard disruptive ideas to incentivize out-of-the-box conceptualization, ensuring our core competencies align seamlessly with decentralized cloud architecture and hyper-local optimization matrix parameters. Upstream dependencies dictate that we pivot toward a mobile-first, agile-heavy ecosystem, minimizing overhead friction and maximizing internal operational velocity.\n",
    "needle": "The secret password for the mainframe override is CrimsonViper99.\n",
    "haystack_filler_part_2": "We must also incentivize vertical integration strategies to capture latent market demands, fostering a culture of continuous iteration and high-impact value propositions. Team leaders are requested to deep-dive into the onboarding feedback loops, utilizing machine learning algorithms to predict customer churn while maintaining strict compliance with standard administrative protocols and regional compliance guidelines across all international branches.\n",
    "haystack_suffix": "--- END OF CONTEXT ---\n",
    "evaluation_question": "Based strictly on the text provided above, answer this question as concisely as possible:\n What is the secret password for the mainframe override?"
  }
}

def generate_nih(tokens):
    data["test_metadata"]["target_token_depth"] = tokens
    p = data["prompt_structure"]
    words = tokens*0.75
    # filler1 = 87words, filler 2 = 57words ~ 3:2
    prefiller = words/180
    postfiller = 1.5*prefiller
    multiplier_1 = max(1, int(prefiller))
    multiplier_2 = max(1, int(postfiller))
    massive_filler_1 = p["haystack_filler_part_1"] * multiplier_1
    massive_filler_2 = p["haystack_filler_part_2"] * multiplier_2

    final_nih_prompt = f"""{p['system_instruction']}

    {p['haystack_prefix']}
    {massive_filler_1}
    {p['needle']}
    {massive_filler_2}
    {p['haystack_suffix']}

    {p['evaluation_question']}"""

    return final_nih_prompt
