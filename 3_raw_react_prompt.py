import inspect
import re
import ollama
from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()


MAX_ITERATION = 10
MODEL = "gemma-assistance"

# --- Tools --- #

@traceable(name="Get Product Price", run_type="tool")
def get_product_price(product: str) -> float:
    """
    Look up the price of a product from the catalog.
    """
    print(f"    >>   Looking up price for product: {product}\n\n")
    
    prices = {
        "laptop": 1299.99,
        "headphones": 199.99,
        "smartphone": 899.99,
        "tablet": 499.99,
        "monitor": 299.99,
    }
    
    return prices.get(product.lower(), 0.0)

@traceable(name="Apply Discount", run_type="tool")
def apply_discount(price: float, discount_tier: float) -> float:
    """
    Apply a discount tier to the price and return the discounted price.
    Available discount tiers:
    gold, silver, bronze
    """
    print(f"    >>   Applying discount tier: {discount_tier} to price: {price}\n\n")
    
    discount_percentages = {
        "gold": 23,
        "silver": 12,
        "bronze": 5,
    }
    
    discount_percentage = discount_percentages.get(discount_tier.lower(), 0)
    discounted_price = price * (1 - discount_percentage / 100)
    
    return round(discounted_price, 2)


tool_dict = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount
}

question = "What is the price of a laptop with a gold discount?"


def get_tool_descriptions(tool_dict):
    descriptions = []
    
    for tool_name, tool_function in tool_dict.items():
        # __wrapped__ bypasses decorator wrappers (e.g. @traceable adds *, config = None)
        original_function = getattr(tool_function, "__wrapped__", tool_function)
        signature =  inspect.signature(original_function)
        docstring = inspect.getdoc(tool_function) or ""
        descriptions.append(f"{tool_name}{signature} - {docstring}")
    
    return "\n".join(descriptions)

tool_descriptions = get_tool_descriptions(tool_dict)
tool_names = ", ".join(tool_dict.keys())

react_prompt = f"""
STRICT RULES - You must follow this exactly:
1. NEVER Guess or assume any product price. You must call get_product_price first to get the real price.
2. Only call apply_discount after you have received a price from get_product_price. Pass the exact price returned by get product price
3. Never calculate discounts yourself using math. Always use the apply discount tool
4. If the user does not specify a discount tier, ask them which tier to use. Do not assume one.

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
# Thought:
"""

@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat(model, messages, options):
    return ollama.chat(model=model, messages=messages, options=options)


@traceable(name="Ollama Agent Loop")
def run_agent(question: str):
    
    print(">>>>>>>>>> Question: <<<<<<<<<<<<<<")
    print("=" * 50)
    
    
    prompt = react_prompt.format(question=question)
    scratchpad = ""
    
    for iteration in range(1, MAX_ITERATION + 1):
        print(f'\n ------------Iteration {iteration} -----------------\n\n')
        full_prompt = prompt + scratchpad
        
        reponse = ollama_chat(
            model = MODEL,
            messages= [{"role": "user", "content": full_prompt}],
            options = {"stop": ["\nObservation"], "temperature": 0},
            )
        
        output = reponse.message.content
        print(f"LLM Output: \n{output}\n")
        
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print("=" * 50)
            print(f"Final Answer: {final_answer}")
            return final_answer
        
        # if no tool calls, this is the final answer