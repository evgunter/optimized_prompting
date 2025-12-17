from optimized_prompting import OptimizablePromptEmbeddings
import torch

device = torch.device('cpu')
embeddings = OptimizablePromptEmbeddings.from_text(
    text='test',
    model_name='facebook/opt-125m',
    device=device,
    num_tokens=10
)

# Test direct generation without input_text
embeddings.optimize(
    target_text=' is a test',
    context_text='This',
    learning_rate=0.1,
    num_steps=20,
    verbose=False
)

# Check what forward returns
soft_opt = embeddings.soft_prompt_optimizer
test_ids = embeddings.tokenizer("This", return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
outputs = soft_opt.forward(input_ids=test_ids)
print(f"Forward output type: {type(outputs)}")
print(f"Has hidden_states: {hasattr(outputs, 'hidden_states')}")
print(f"Has last_hidden_state: {hasattr(outputs, 'last_hidden_state')}")
if outputs.hidden_states:
    print(f"Hidden states len: {len(outputs.hidden_states)}")
    print(f"Last hidden state shape: {outputs.hidden_states[-1].shape}")
else:
    print("Hidden states is None or empty")

# Manual generation test
print("\nManual generation test:")
generated_ids = embeddings.model.generate(
    inputs_embeds=outputs.hidden_states[-1],
    max_new_tokens=10,
    do_sample=False,
    pad_token_id=embeddings.tokenizer.pad_token_id
)
print(f"Generated IDs shape: {generated_ids.shape}")
print(f"Input was {outputs.hidden_states[-1].shape[1]} positions (10 soft + 1 'This')")
print(f"Generated only {generated_ids.shape[1]} tokens total")
print(f"Generated IDs: {generated_ids[0].tolist()}")

# Decode full sequence
full_text = embeddings.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
print(f"Full decoded: '{full_text}'")

# Decode skipping soft prompts (10 tokens)
if generated_ids.shape[1] > 10:
    text_after_soft = embeddings.tokenizer.decode(generated_ids[0][10:], skip_special_tokens=True)
    print(f"After soft prompts: '{text_after_soft}'")

# Try generation via method
result = embeddings.generate(input_text='This', max_new_tokens=10, do_sample=False)
print(f'Method generated: "{result}"')
print(f'Length: {len(result)}')