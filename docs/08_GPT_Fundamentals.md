Chapter 8: GPT Fundamentals

1. What is GPT?

GPT stands for Generative Pre-trained Transformer.

It is a type of autoregressive language model that uses the Transformer architecture to generate text.

Let's understand each word:

Generative

The model generates new content, especially text, based on patterns learned during training.

Pre-trained

The model is initially trained on a dataset to learn general language patterns.

It can then be further adapted through fine-tuning or other training techniques.

Transformer

A neural network architecture that uses attention mechanisms to process relationships between tokens.

GPT uses a decoder-only Transformer architecture.

2. How Does GPT Work?

GPT predicts the next token based on the previous tokens in a sequence.

Example:

Input:  Artificial Intelligence is

Prediction: changing

Next input: Artificial Intelligence is changing

The model repeats this process to generate a sequence of tokens.

Basic workflow:

1. Receive input text.
2. Convert text into token IDs.
3. Convert token IDs into embeddings.
4. Add positional information.
5. Process tokens through Transformer decoder blocks.
6. Generate scores for possible next tokens.
7. Convert scores into probabilities.
8. Select the next token.
9. Repeat the process.

          INPUT TEXT
               |
               v
           TOKENIZER
               |
               v
           TOKEN IDS
               |
               v
         TOKEN EMBEDDINGS
               |
               v
      POSITIONAL INFORMATION
               |
               v
      TRANSFORMER DECODER
               |
               v
         OUTPUT LOGITS
               |
               v
          SOFTMAX
               |
               v
       NEXT TOKEN SELECTION
               |
               v
        GENERATED TEXT

3. What is a Transformer?

Transformer is a deep learning architecture introduced in the research paper:

Attention Is All You Need (2017)

Transformers use attention mechanisms to process relationships between tokens in a sequence.

They are widely used in:

- Large Language Models
- Machine Translation
- Text Generation
- Question Answering
- Text Summarization

Unlike traditional RNNs, Transformers can process multiple input positions in parallel during training.

4. Encoder vs Decoder

The original Transformer architecture contains two main components.

Encoder

The encoder processes input tokens and creates contextual representations.

It is commonly associated with understanding or representing input sequences.

Example architecture: BERT.

Decoder

The decoder generates output tokens using available context.

In an autoregressive decoder, each position can access only the current and preceding tokens.

Example architecture: GPT.

Encoder-Decoder

An encoder-decoder Transformer contains both components.

Example architecture: T5.

Architecture| Main Structure| Example
Encoder-only| Encoder| BERT
Decoder-only| Decoder| GPT
Encoder-decoder| Both| T5

5. What is Decoder-Only Architecture?

GPT uses a decoder-only Transformer architecture.

It contains multiple Transformer decoder blocks stacked on top of one another.

Each block processes token representations using:

1. Masked self-attention.
2. Feed-forward neural network.
3. Residual connections.
4. Layer normalization.

The exact ordering of normalization and sublayers can vary between Transformer implementations.

A simplified GPT architecture:

         INPUT TOKEN IDS
                 |
                 v
          TOKEN EMBEDDING
                 |
                 v
        POSITIONAL EMBEDDING
                 |
                 v
        TRANSFORMER BLOCK 1
                 |
                 v
        TRANSFORMER BLOCK 2
                 |
                 v
        TRANSFORMER BLOCK 3
                 |
                 v
          FINAL NORMALIZATION
                 |
                 v
          OUTPUT PROJECTION
                 |
                 v
             LOGITS

6. What is Self-Attention?

Self-attention is a mechanism that allows each token to calculate how much attention it should pay to other tokens in the available context.

Example:

The animal didn't cross the road because it was tired.

To interpret "it", the model needs to consider the surrounding context.

Self-attention helps the model build contextual representations by combining information from relevant tokens.

7. Query, Key and Value (Q, K, V)

Self-attention uses three learned projections:

- Query (Q)
- Key (K)
- Value (V)

Query

Represents what information a token is looking for.

Key

Represents information that a token makes available for matching.

Value

Contains the information that can be combined based on attention scores.

The model calculates similarity between queries and keys, then uses the resulting attention weights to combine values.

8. Scaled Dot-Product Attention

The attention mechanism uses the following mathematical formula:

[
Attention(Q,K,V) =
softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
]

Where:

- Q = Query matrix
- K = Key matrix
- V = Value matrix
- (d_k) = Dimension of the key vectors
- (K^T) = Transpose of the key matrix
- Softmax = Converts attention scores into normalized weights

The scaling factor helps keep the attention scores at a suitable magnitude.

9. What is Causal Masking?

Causal masking prevents a GPT model from accessing future tokens when predicting the next token.

Example:

Tokens: The cat is happy

Position 1: The
Can see: The

Position 2: cat
Can see: The, cat

Position 3: is
Can see: The, cat, is

Position 4: happy
Can see: The, cat, is, happy

The model must not use future tokens to predict earlier positions.

A causal mask ensures that each token can attend only to itself and preceding tokens.

This is essential for autoregressive language modelling.

10. What is Multi-Head Attention?

Multi-head attention uses multiple attention heads.

Each head learns different attention patterns.

For example, different heads may learn to focus on:

- Nearby tokens
- Important words
- Grammatical relationships
- Long-range relationships

The outputs of all heads are combined and projected into a final representation.

11. What is a Feed-Forward Network?

A feed-forward network is a neural network applied independently to each token position after the attention operation.

It typically consists of:

1. A linear transformation.
2. A non-linear activation function.
3. Another linear transformation.

It helps the model transform and process the information produced by attention.

12. What are Residual Connections?

Residual connections add the input of a sublayer to its output.

Simplified equation:

[
Output = Input + Sublayer(Input)
]

They help information and gradients flow through deep neural networks.

13. What is Layer Normalization?

Layer Normalization normalizes the feature values within each token representation.

It helps stabilize neural network training.

GPT implementations use normalization layers inside their Transformer blocks.

14. What are Logits?

Logits are the raw scores generated by the model before applying softmax.

For example:

Possible next tokens:

hello  → 2.5
world  → 1.2
there  → 0.8

These scores are not probabilities.

Softmax converts logits into a probability distribution.

15. What is Softmax?

Softmax converts a vector of logits into probabilities.

Formula:

[
softmax(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}
]

The resulting probabilities:

- Are between 0 and 1.
- Sum to 1.
- Represent the model's relative predicted likelihood for each candidate token.

The model can use these probabilities to select the next token.

16. What is Cross-Entropy Loss?

Cross-entropy loss measures the difference between the predicted probability distribution and the correct target token.

During GPT training:

1. The model receives input tokens.
2. It predicts the next token at each position.
3. Its predictions are compared with the actual next tokens.
4. Cross-entropy loss measures prediction error.
5. Backpropagation calculates gradients.
6. The optimizer updates model parameters.

Our MiniGPT model will use cross-entropy loss for next-token prediction.

17. GPT Training vs GPT Inference

Training

During training:

- The model receives training sequences.
- It predicts next tokens at multiple positions.
- Predictions are compared with target tokens.
- Loss is calculated.
- Model parameters are updated.

Inference

During inference:

- The model receives a prompt.
- It predicts the next token.
- A token is selected.
- The selected token is added to the context.
- The process repeats to generate text.

Training| Inference
Learns model parameters| Uses learned parameters
Calculates loss| Generates predictions
Uses backpropagation| Does not update parameters
Uses input-target sequences| Uses a prompt and generated context

18. Connection to MiniGPT

This chapter introduces the architecture we will implement in our project.

Our MiniGPT will contain:

1. Character-level tokenizer.
2. Token embeddings.
3. Positional embeddings.
4. Causal self-attention.
5. Multi-head attention.
6. Feed-forward networks.
7. Residual connections.
8. Layer normalization.
9. Transformer decoder blocks.
10. Output projection layer.

We will train this model using next-token prediction on Tiny Shakespeare.

The objective is to understand each component and implement it ourselves using Python and PyTorch.

19. Chapter Summary

GPT is an autoregressive language model based on the decoder-only Transformer architecture.

Important concepts:

- Generative Pre-trained Transformer
- Transformer architecture
- Decoder-only architecture
- Self-attention
- Query, Key and Value
- Scaled dot-product attention
- Causal masking
- Multi-head attention
- Feed-forward networks
- Residual connections
- Layer normalization
- Logits and softmax
- Cross-entropy loss
- Training and inference

Understanding these concepts is essential before implementing the MiniGPT architecture.
