Chapter 7: Large Language Model (LLM) Fundamentals

1. What is a Large Language Model?

A Large Language Model (LLM) is a deep learning model trained on large amounts of text data to understand language patterns and generate text.

LLMs learn statistical relationships between tokens and use those relationships to predict likely next tokens.

They can perform tasks such as:

- Text generation
- Question answering
- Text summarization
- Language translation
- Code generation
- Text classification
- Conversational AI

Examples of LLM families include GPT, Llama, and Gemini.

2. How Does an LLM Work?

A simplified LLM workflow consists of two major stages:

Training

The model learns patterns from training data by adjusting its parameters.

Inference

The trained model receives an input and generates an output.

Basic workflow:

        TRAINING DATA
              |
              v
         TOKENIZATION
              |
              v
       NUMERICAL TOKENS
              |
              v
        MODEL TRAINING
              |
              v
         TRAINED LLM
              |
              v
         USER PROMPT
              |
              v
          INFERENCE
              |
              v
        GENERATED TEXT

3. What is a Token?

A token is a unit of text processed by a language model.

Depending on the tokenizer, a token may represent:

- A complete word
- Part of a word
- A character
- Punctuation
- A byte-level unit

Example:

Text: I love programming.

Possible tokens:
["I", " love", " programming", "."]

The exact tokenization depends on the tokenizer.

LLMs process token IDs rather than directly processing ordinary text.

4. What is a Tokenizer?

A tokenizer converts text into tokens and then maps those tokens to numerical IDs.

Example:

Input:
Hello World

Tokens:
["Hello", " World"]

Token IDs:
[15496, 2159]

The numbers above are illustrative; actual IDs depend on the tokenizer.

Two important operations:

Encoding

Converts text into token IDs.

Decoding

Converts token IDs back into readable text.

In MiniGPT, we will initially implement a character-level tokenizer.

5. What is an Embedding?

An embedding converts a token ID into a vector of numerical values.

A token ID is simply an integer. An embedding provides a learned vector representation that a neural network can process.

Illustrative example:

Token ID: 5

Embedding:
[0.21, 0.45, 0.12, 0.87]

The embedding values are learned during training.

In GPT-style models, token embeddings are combined with positional information so the model can process both token identity and sequence position.

6. What is a Context Window?

A context window is the maximum amount of token context a model can process in one forward pass.

Example:

If a model has a context length of 128 tokens, it can process up to 128 tokens in that input sequence.

The context window affects:

- How much previous text the model can use.
- How long an input sequence can be.
- How much context is available for generating the next token.

In MiniGPT, we will begin with a small context length to keep training manageable.

7. What is Next-Token Prediction?

Next-token prediction is the central training objective of a standard autoregressive GPT-style language model.

The model receives a sequence of tokens and learns to predict the token that follows each position.

Example:

Input:
The cat is

Target:
happy

During training, a sequence can provide multiple input-target pairs.

Example:

Input:  The cat is
Target: cat is happy

The model learns to predict the next token at each position.

This is called causal language modelling because predictions are made using only the available preceding context.

8. What is Pretraining?

Pretraining is the initial training stage in which a model learns general patterns from a large dataset.

For a GPT-style model, pretraining commonly involves predicting the next token in text sequences.

During pretraining, the model learns:

- Language patterns
- Grammar
- Word relationships
- Sentence structures
- Some factual associations present in its training data

Our MiniGPT model will use Tiny Shakespeare as a small educational training corpus.

9. What is Fine-Tuning?

Fine-tuning is the process of continuing training a pretrained model on a more specific dataset or task.

Example:

A general language model can be further trained on programming-related data to improve its performance on programming tasks.

Important distinction:

- Pretraining teaches general patterns from a broad dataset.
- Fine-tuning adapts an existing trained model to a more specific purpose.

Our first MiniGPT implementation will focus on training a small model from scratch rather than fine-tuning an existing GPT model.

10. What is Inference?

Inference is the process of using a trained model to generate predictions or outputs.

For an LLM:

1. The user provides a prompt.
2. The tokenizer converts the prompt into token IDs.
3. The model processes the token sequence.
4. The model produces scores for possible next tokens.
5. A token is selected.
6. The selected token is added to the context.
7. The process repeats to generate more text.

11. What are Model Parameters?

Parameters are numerical values learned by a model during training.

In a GPT-style Transformer, parameters include:

- Token embedding weights
- Positional embedding weights, when learned
- Attention projection weights
- Feed-forward network weights
- Biases, where used
- Layer normalization parameters

The model updates these values during training to reduce prediction loss.

The number of parameters is one measure of model size, but it does not alone determine model quality.

12. What is an Optimizer?

An optimizer updates model parameters using gradients calculated during backpropagation.

Common optimizers include:

- Stochastic Gradient Descent (SGD)
- Adam
- AdamW

AdamW is commonly used to train Transformer-based language models.

We will use an optimizer in MiniGPT to update the model parameters during training.

13. What is Temperature?

Temperature is a generation setting that controls how concentrated or varied the next-token probability distribution is.

- Lower temperature generally makes generation more predictable.
- Higher temperature generally makes generation more varied.

Temperature does not change the model's learned parameters. It changes how token selection is performed during generation.

14. What are Top-K and Top-P Sampling?

These are methods for selecting the next token during text generation.

Top-K Sampling

Top-K restricts token selection to the K most likely candidate tokens.

Example:

If K = 5, the model considers the five highest-scoring candidates after probability processing.

Top-P Sampling

Top-P, also called nucleus sampling, selects from the smallest group of likely tokens whose cumulative probability reaches a chosen threshold.

Both techniques can influence the diversity of generated text.

15. What is Hallucination?

A hallucination occurs when a language model generates information that is incorrect, unsupported, or misleading.

LLMs generate text based on patterns learned during training and the available context. Their outputs are not guaranteed to be factually correct.

Generated information should be verified when accuracy matters.

16. Important LLM Terminology

Term| Meaning
LLM| Large Language Model
Token| Unit of text processed by a model
Tokenizer| Converts text into tokens and token IDs
Vocabulary| Collection of tokens supported by a tokenizer
Embedding| Learned numerical representation of a token
Context Window| Maximum token context processed in one forward pass
Pretraining| Initial training on a broad dataset
Fine-Tuning| Further training on a specific dataset or task
Inference| Using a trained model to produce outputs
Parameters| Values learned during training
Optimizer| Algorithm used to update parameters
Temperature| Controls randomness during token selection
Hallucination| Incorrect or unsupported generated information

17. Connection to MiniGPT

This chapter introduces the main concepts we will implement in MiniGPT.

Our project will follow this workflow:

1. Load the Tiny Shakespeare dataset.
2. Create a character-level tokenizer.
3. Build a vocabulary.
4. Encode text into token IDs.
5. Prepare input and target sequences.
6. Create token embeddings.
7. Add positional embeddings.
8. Build Transformer decoder blocks.
9. Train the model using next-token prediction.
10. Calculate cross-entropy loss.
11. Update parameters using backpropagation and AdamW.
12. Generate text using autoregressive inference.

This will help us understand the internal working of a small GPT-style language model.

18. Chapter Summary

Large Language Models are deep learning models trained to learn language patterns and process token sequences.

Important concepts:

- Tokens and tokenizers
- Vocabulary
- Encoding and decoding
- Embeddings
- Context windows
- Next-token prediction
- Pretraining
- Fine-tuning
- Inference
- Model parameters
- Optimizers
- Temperature
- Top-K and Top-P sampling

These concepts are essential for understanding GPT architecture and building MiniGPT.
