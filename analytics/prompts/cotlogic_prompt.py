import json

# evaluate multi-step reasoning depth
reasoning_data = {
  "test_metadata": {
    "test_id": "cot_depth_003",
    "target_reasoning_steps": 5,
    "constraint_type": "directed_acyclic_graph_reasoning"
  },
  "prompt_structure": {
    "system_instruction": "You are an advanced logical reasoning engine. Solve the problem by showing your step-by-step Chain of Thought (CoT). State your explicit deduction for every step before moving to the next. Your final answer must be a single integer.",
    "rule_template": "Rule {idx}: If item '{source}' is updated, then item '{target}' must change its value by {operation}.",
    "base_state_prefix": "Initial System State:\n",
    "question_template": "Question:\nIf we change '{start_item}' to {start_value}, what is the final absolute value of '{end_item}' after all rules trigger sequentially?"
  }
}

def generate_reasoning_test(steps):
    reasoning_data["test_metadata"]["target_reasoning_steps"] = steps
    p = reasoning_data["prompt_structure"]
    
    # Generate sequential items (Item_A -> Item_B -> Item_C ...)
    items = [f"Item_{chr(65 + i)}" for i in range(steps + 1)] # Item_A, Item_B...
    
    # Construct the sequential rules dynamically
    rules_list = []
    current_value = 10 # Base start value
    
    for i in range(steps):
        # Create alternating mathematical steps (+5, *2, -3, etc.)
        if i % 3 == 0:
            op_text = "adding 5"
        elif i % 3 == 1:
            op_text = "multiplying by 2"
        else :
            op_text = "substracting 3"
            
        rule = p["rule_template"].format(
            idx=i+1, 
            source=items[i], 
            target=items[i+1], 
            operation=op_text
        )
        rules_list = rules_list + [rule]

    # Format the prompt components
    rules_block = "\n".join(rules_list)
    initial_state = f"{p['base_state_prefix']}{items[0]} = {current_value}"
    question = p["question_template"].format(
        start_item=items[0], 
        start_value=current_value, 
        end_item=items[-1]
    )

    final_cot_prompt = f"""{p['system_instruction']}

    SYSTEM LOGIC RULES:
    {rules_block}

    {initial_state}

    {question}

    Show your step-by-step reasoning line by line, then conclude with 'FINAL_ANSWER: [number]'."""

    return final_cot_prompt
