# GPT-2 (124M) progress

Last updated: 2026-12-20. Following Karpathy's "Let's reproduce GPT-2".

## Done (Section 1, 13:47 onwards)
- `train_gpt2.py`: `CasualSelfAttention`, `MLP`, `Block`, `GPTConfig`, `GPT.__init__`
- Covered: pre-norm vs post-norm; attention = communicate, MLP = think

## Fix first
- `n_embd` vs `n_embed`: `CasualSelfAttention.__init__` reads `config.n_embd`,
  but `GPTConfig` defines `n_embed`, so building the model will fail.
- Typo: `CasualSelfAttention` -> `CausalSelfAttention`

## Next
1. Load the Hugging Face GPT-2 weights (28:08)
2. Forward pass to logits (31:00)
3. Sampling: init, tokenization, loop, device (33:31 to 45:50)

## After Section 1
- Summarize the key notes to remember (maybe as artifacts)

## Later
- Finish the video, understand every concept, then pick one add-on for the CV repo
