Chapter 6: Generative Artificial Intelligence (Generative AI)

1. What is Generative AI?

Generative Artificial Intelligence (Generative AI) is a branch of AI that focuses on creating new content based on patterns learned from training data.

Unlike systems that only classify or predict predefined outputs, generative models can produce new content.

Generative AI can create:

- Text
- Images
- Audio
- Music
- Videos
- Computer code

Examples

- A chatbot generating an answer to a question.
- An AI system generating an image from a text description.
- An AI tool generating code from a programming requirement.
- A language model summarizing a long document.

2. How Does Generative AI Work?

Generative AI models learn patterns and structures from training data.

A simplified workflow:

1. Collect training data.
2. Preprocess the data.
3. Train a model to learn patterns.
4. Provide an input or prompt.
5. Generate new content based on the learned patterns.
6. Return the generated output.

       TRAINING DATA
             |
             v
       DATA PROCESSING
             |
             v
        MODEL TRAINING
             |
             v
       TRAINED MODEL
             |
             v
        USER PROMPT
             |
             v
       CONTENT GENERATION
             |
             v
       GENERATED OUTPUT

3. Traditional AI vs Generative AI

Traditional AI| Generative AI
Often classifies or predicts| Creates new content
Commonly produces predefined categories or values| Produces text, images, audio and other content
Example: Spam detection| Example: Text generation
Example: Fraud detection| Example: Image generation

Both types of AI can use machine learning and deep learning.

4. Types of Generative AI Models

Different architectures can learn to generate different types of content.

4.1 Generative Adversarial Networks (GANs)

GANs consist of two neural networks:

- Generator
- Discriminator

The generator creates synthetic data.

The discriminator tries to distinguish real data from generated data.

Both networks are trained in competition with each other.

Applications:

- Image generation
- Image enhancement
- Synthetic data generation

4.2 Variational Autoencoders (VAEs)

VAEs are generative models that learn a probabilistic representation of data in a latent space.

They can generate new samples by sampling from the learned latent distribution.

Applications:

- Image generation
- Data representation
- Synthetic data generation

4.3 Autoregressive Models

Autoregressive models generate data one element at a time based on previously generated elements.

For language models, the next token is predicted using the preceding context.

Example:

Input: Machine Learning is

Next token: powerful

GPT uses autoregressive next-token prediction.

4.4 Diffusion Models

Diffusion models learn to generate data by reversing a gradual noising process.

They are widely used in image generation.

Applications:

- Image generation
- Image editing
- Audio generation

5. What is a Prompt?

A prompt is an input given to a generative AI model to guide its output.

Example:

Prompt:
Explain Machine Learning in simple words.

Generated Output:
Machine Learning is a branch of AI that allows
computers to learn patterns from data.

The quality and clarity of a prompt can influence the generated result.

6. What is a Large Language Model?

A Large Language Model (LLM) is a deep learning model trained on large amounts of text data to learn language patterns.

LLMs can perform tasks such as:

- Text generation
- Question answering
- Summarization
- Translation
- Code generation
- Text classification

GPT is one family of autoregressive language models.

7. Generative AI vs Large Language Models

Generative AI is the broader category of AI systems that generate content.

LLMs are a category of models focused primarily on language.

Generative AI| LLM
Broad category| Specialized type of model
Can generate images, audio, text and more| Primarily works with language and text
Includes GANs and diffusion models| Includes GPT-style language models
Example: Image generation| Example: Next-token prediction

Not every Generative AI model is an LLM, and not every LLM is designed for every type of content generation.

8. What is GPT?

GPT stands for Generative Pre-trained Transformer.

Each word describes an important part of the model.

Generative

The model generates new content, such as text.

Pre-trained

The model is first trained on a large dataset to learn general patterns before it may be adapted for specific tasks.

Transformer

The model uses the Transformer neural network architecture.

GPT uses a decoder-only Transformer architecture and predicts the next token based on previous context.

9. What is Autoregressive Text Generation?

Autoregressive text generation means generating one token at a time.

The newly generated token becomes part of the context used to predict the next token.

Example:

Step 1: The
Step 2: The sun
Step 3: The sun is
Step 4: The sun is bright

The model repeats this process until it reaches a stopping condition or a maximum generation length.

This is the basic generation approach we will implement in MiniGPT.

10. Important Generative AI Terminology

Term| Meaning
Model| A trained computational system
Training Data| Data used to train the model
Prompt| Input given to the model
Generation| Creating new content
Token| A unit of text processed by a language model
Embedding| Numerical vector representation of a token
Context| Information available to the model when generating
Inference| Using a trained model to produce an output
Fine-tuning| Further training a pretrained model on a specific dataset
Temperature| Controls randomness during token selection
Hallucination| Generated information that is incorrect or unsupported

11. Applications of Generative AI

Text Generation

Creating articles, explanations, summaries and other text.

Code Generation

Generating programming code from natural-language instructions.

Image Generation

Creating images from text prompts or other inputs.

Audio Generation

Creating speech, music and other audio.

Video Generation

Generating or modifying video content.

Conversational AI

Building systems that interact with users through natural language.

12. Limitations of Generative AI

Generative AI has several limitations:

- It can generate incorrect information.
- It can reflect biases in training data.
- It may struggle with complex reasoning.
- Training can require significant computational resources.
- Generated content needs appropriate verification.
- Models may have limited knowledge of events after their training data cutoff.

13. Connection to MiniGPT

MiniGPT is an educational Generative AI project focused on text generation.

We will build a small GPT-style language model that learns patterns from the Tiny Shakespeare dataset.

Our project will follow these steps:

1. Load the text dataset.
2. Build a tokenizer.
3. Convert text into token IDs.
4. Create training sequences.
5. Build token and positional embeddings.
6. Implement Transformer decoder blocks.
7. Train the model using next-token prediction.
8. Generate new text autoregressively.

The goal is to understand how a GPT-style model works internally rather than simply using an existing pretrained language model.

14. Chapter Summary

Generative AI focuses on creating new content using patterns learned from data.

Important concepts:

- Generative AI
- GANs
- VAEs
- Autoregressive models
- Diffusion models
- Prompts
- Large Language Models
- GPT
- Autoregressive generation
- Model inference

GPT is an autoregressive language model based on the Transformer architecture. These concepts provide the foundation for building MiniGPT.
