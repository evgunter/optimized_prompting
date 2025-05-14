## Overview

This is a project to investigate whether it is possible to use gradient methods to optimize the cached prompt activations—and maybe even the prompt itself.

## Why
Prompting is an incredibly useful tool for eliciting the desired type of response from a language model.
It is intuitive, interpretable, fast, cheap, and fairly effective.
Alternate approaches which require model training, like fine-tuning and RL, are much more expensive.
However, prompting has some downsides compared to training-based methods—it's ad-hoc, it can be unclear how to improve a prompt and require lots of human effort and evaluations, and less expressive (especially relevant when a dataset exists which is too long to include as few-shot examples).

It might be possible to add some of the benefits of training while maintaining the benefits of prompting by starting out with a hand-written prompt, then using fine-tuning methods on the values stored in the prompt activation cache.
Then these values can be served just like a normal prompt cache, but are now optimized for the desired response instead of being arbitrary.
There's reason to expect tuning a small number of parameters to have a meaningful impact on output—e.g. [LoRAs](https://arxiv.org/abs/2106.09685) do this.

It might even be possible to use these values to find a new and improved text prompt using methods similar to [Universal and Transferable Adversarial Attacks on Aligned Language Models](https://arxiv.org/abs/2307.15043).
This would allow the technique to be applied even to closed-source models, by fine-tuning prompt activations and rederiving a prompt using an open-source model, and then using the derived prompt with the closed-source model; the benefits would likely transfer as the jailbreak prompts did.

Or maybe fine-tuning won't really do anything.
Maybe the entire idea is incoherent!
I'll try to find out.
