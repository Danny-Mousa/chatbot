import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import threading

# Model configuration
model_name = "microsoft/Phi-3.5-mini-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# Using attn_implementation="eager" and float16 for faster CPU inference
# float16 is often faster on modern CPUs and uses half the memory
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float32, # Keep float32 for maximum CPU compatibility, or use bfloat16 if supported
    device_map="cpu",
    trust_remote_code=True,
    low_cpu_mem_usage=True,
    attn_implementation="eager"
)

# Set pad token if missing
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

SYSTEM_PROMPT = "You are a helpful assistant."

# Global lock to prevent concurrent generation on CPU which causes timeouts
model_lock = threading.Lock()

def add_user_message(message, chat_history):
    chat_history.append({"role": "user", "content": message})
    return chat_history, ""

def generate_response(chat_history):
    # Build messages
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in chat_history:
        content = turn.get("content", "")
        if isinstance(content, list):
            text_content = "".join([item.get("text", "") if isinstance(item, dict) else str(item) for item in content])
            content = text_content
        messages.append({"role": turn["role"], "content": str(content)})

    # Apply template
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=1024)

    # Use a lock to ensure only one request is processed at a time
    # This prevents CPU thrashing which leads to SSE timeouts in the browser
    with model_lock:
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=False 
        )

    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    chat_history.append({"role": "assistant", "content": response})
    return chat_history

def clear_all():
    return [], ""

# Gradio interface with concurrency limits
with gr.Blocks(title="Phi-3.5 Chatbot") as demo:
    gr.Markdown("# 💬 Phi-3.5 Mini Chatbot")
    gr.Markdown("Running on CPU. Note: First response may take a moment.")

    chatbot = gr.Chatbot(label="Conversation", height=500, show_label=False, )
    
    with gr.Row():
        msg = gr.Textbox(label="Your message", placeholder="Type here...", scale=9, container=False)
        send_btn = gr.Button("Send", scale=1, variant="primary")
    clear_btn = gr.Button("Clear Chat")

    # Event handlers
    msg.submit(add_user_message, [msg, chatbot], [chatbot, msg]).then(
        generate_response, [chatbot], [chatbot]
    )
    send_btn.click(add_user_message, [msg, chatbot], [chatbot, msg]).then(
        generate_response, [chatbot], [chatbot]
    )
    clear_btn.click(clear_all, None, [chatbot, msg])

if __name__ == "__main__":
    # Setting concurrency_limit=1 helps prevent the server from being overwhelmed
    demo.queue(default_concurrency_limit=1).launch()