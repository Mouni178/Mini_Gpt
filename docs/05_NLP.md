Chapter 5: Natural Language Processing (NLP)

1. What is Natural Language Processing?

Natural Language Processing (NLP) is a field of Artificial Intelligence that enables computers to understand, process, analyze, and generate human language.

Humans communicate using languages such as English, Hindi, Telugu, and Tamil. Computers work with numerical representations, so NLP techniques help convert language into a form that machines can process.

NLP combines concepts from:

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Linguistics
- Computer Science

Applications of NLP

- Chatbots
- Language translation
- Sentiment analysis
- Text summarization
- Spam detection
- Question answering
- Speech recognition
- Text generation

2. How Does NLP Work?

A typical NLP workflow involves:

1. Collecting text data.
2. Cleaning and preprocessing the text.
3. Splitting text into smaller units.
4. Converting text into numerical representations.
5. Processing the numerical data using an NLP model.
6. Producing an output such as a classification, translation, or generated response.

       RAW TEXT
           |
           v
    TEXT PREPROCESSING
           |
           v
       TOKENIZATION
           |
           v
  NUMERICAL REPRESENTATION
           |
           v
       NLP MODEL
           |
           v
         OUTPUT

The exact workflow depends on the NLP task and model architecture.

3. Text Preprocessing

Text preprocessing prepares raw text for further processing.

Common techniques include:

3.1 Lowercasing

Converts uppercase characters into lowercase.

Example:

"HELLO WORLD" → "hello world"

3.2 Removing Punctuation

Removes punctuation marks when they are not useful for the task.

Example:

"Hello, World!" → "Hello World"

Punctuation should not always be removed. It can carry important meaning in language models.

3.3 Removing Stop Words

Stop words are common words such as "is", "the", "a", and "an".

Some traditional NLP tasks remove these words to simplify text.

However, modern language models generally preserve them because they contribute to sentence meaning.

3.4 Stemming

Stemming reduces words to an approximate root form.

Example:

playing → play
studies → studi

The resulting form may not always be a valid dictionary word.

3.5 Lemmatization

Lemmatization converts words into their dictionary base form.

Example:

running → run
better → good

Unlike stemming, lemmatization considers linguistic information.

4. Tokenization

Tokenization is the process of splitting text into smaller units called tokens.

A token can represent:

- A character
- A word
- A subword
- A punctuation mark

Example:

Input: I love Machine Learning

Tokens:
["I", "love", "Machine", "Learning"]

Tokenization is one of the most important concepts in GPT.

GPT models do not directly process raw text. They process numerical token IDs.

5. Types of Tokenization

5.1 Character-Level Tokenization

Each character becomes a separate token.

Example:

Input: cat

Tokens:
["c", "a", "t"]

Advantages:

- Simple to implement.
- Small vocabulary.
- Can represent any character in the supported character set.

Disadvantages:

- Sequences become longer.
- The model must learn word patterns from individual characters.

We will initially use character-level tokenization in MiniGPT.

5.2 Word-Level Tokenization

Each word becomes a token.

Example:

Input: I love coding

Tokens:
["I", "love", "coding"]

Advantages:

- Easy to understand.
- Often produces shorter sequences than character-level tokenization.

Disadvantages:

- Large vocabulary.
- Unknown words can be difficult to handle.

5.3 Subword Tokenization

Subword tokenization divides words into smaller meaningful or frequently occurring units.

Example:

unhappiness → ["un", "happiness"]

The exact division depends on the tokenizer.

Common approaches include:

- Byte Pair Encoding (BPE)
- WordPiece
- Unigram Language Model

Modern GPT-style models commonly use subword or byte-level tokenization approaches.

6. Vocabulary

A vocabulary is the collection of unique tokens known to a tokenizer.

Example:

Text: banana

Character Vocabulary:
["a", "b", "n"]

Each unique token is assigned a numerical ID.

Example:

vocab = {
    "a": 0,
    "b": 1,
    "n": 2
}

The text "banana" becomes:

[1, 0, 2, 0, 2, 0]

This process converts text into numerical data that a neural network can process.

7. Encoding and Decoding

Encoding

Encoding converts tokens into numerical IDs.

Example:

Text: cat

Token IDs: [2, 0, 3]

Decoding

Decoding converts numerical IDs back into text.

Example:

Token IDs: [2, 0, 3]

Text: cat

Encoding and decoding are essential parts of our MiniGPT tokenizer.

8. Important NLP Tasks

8.1 Text Classification

Assigns text to predefined categories.

Example:

"This product is excellent!"

Output: Positive

8.2 Sentiment Analysis

Identifies the emotional tone or opinion expressed in text.

Common categories:

- Positive
- Negative
- Neutral

8.3 Machine Translation

Converts text from one language into another.

Example:

English → Telugu

8.4 Text Summarization

Produces a shorter version of a longer document while preserving important information.

8.5 Named Entity Recognition (NER)

Identifies entities such as:

- Person names
- Locations
- Organizations
- Dates

Example:

"Google was founded in the United States."

Google → Organization
United States → Location

8.6 Language Modelling

A language model learns statistical patterns in text and estimates the probability of token sequences.

One important task is predicting the next token based on previous tokens.

Example:

Input: The sun rises in the

Possible next token: east

This next-token prediction task is the foundation of GPT-style language modelling.

9. Traditional NLP vs Modern NLP

Traditional NLP| Modern NLP
Often uses manually designed features| Learns representations from data
Uses techniques such as TF-IDF| Uses embeddings and neural networks
Commonly uses statistical models| Commonly uses deep learning
May use separate models for tasks| Can use large pretrained language models
Examples: Naive Bayes, TF-IDF| Examples: BERT, GPT

Traditional NLP techniques are still useful in many applications.

10. Word Embeddings

Word embeddings represent words or tokens as numerical vectors.

Instead of representing a word only as a unique ID, an embedding gives it a vector of numbers that a model can learn.

Example:

"cat" → [0.2, 0.5, 0.1, 0.8]

"dog" → [0.3, 0.6, 0.2, 0.7]

These are illustrative values, not actual pretrained embeddings.

Embeddings help neural networks learn useful representations of tokens.

In MiniGPT, we will learn how token embeddings are created and trained.

11. NLP and Large Language Models

Large Language Models (LLMs) are deep learning models trained on large amounts of text data.

They can perform tasks such as:

- Text generation
- Question answering
- Summarization
- Translation
- Code generation

GPT is a type of autoregressive language model based on the Transformer architecture.

It predicts the next token using the tokens that came before it.

12. Connection to MiniGPT

NLP provides the foundation for our MiniGPT project.

We will use the following concepts:

1. Text data as the training corpus.
2. Tokenization to split text into tokens.
3. Vocabulary to assign unique token IDs.
4. Encoding to convert text into numbers.
5. Embeddings to represent tokens as vectors.
6. Language modelling to predict the next token.
7. Decoding to convert generated token IDs back into readable text.

Our first tokenizer will use character-level tokenization with the Tiny Shakespeare dataset.

Later, we can explore subword tokenization.

13. Chapter Summary

Natural Language Processing enables computers to work with human language.

Important concepts:

- Text preprocessing
- Tokenization
- Character-level tokenization
- Word-level tokenization
- Subword tokenization
- Vocabulary
- Encoding and decoding
- NLP tasks
- Word embeddings
- Language modelling

Tokenization and next-token prediction are especially important for understanding how GPT works.
