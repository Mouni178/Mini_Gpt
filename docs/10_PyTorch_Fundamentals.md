Chapter 10: PyTorch Fundamentals

1. What is PyTorch?

PyTorch is an open-source deep learning framework used to build, train, and run neural networks.

It provides tools for:

- Working with tensors.
- Performing mathematical operations.
- Building neural network layers.
- Calculating gradients automatically.
- Training models using optimizers.
- Using GPUs when available.

Why are we using PyTorch for MiniGPT?

We are building a small GPT-style language model from scratch. PyTorch will help us implement and train its neural network.

We will use PyTorch for:

1. Creating input tensors.
2. Converting tokens into embeddings.
3. Implementing neural network layers.
4. Building attention mechanisms.
5. Calculating prediction loss.
6. Updating model parameters.
7. Training our GPT model.

Important: We are building the GPT architecture ourselves. PyTorch is our deep learning framework, not a pretrained GPT model.

---

2. Installing PyTorch

Install PyTorch in your Python environment.

pip install torch

Install NumPy as well:

pip install numpy matplotlib

Check whether PyTorch is installed:

import torch

print(torch.__version__)

If the version is printed, PyTorch is installed successfully.

---

3. Understanding Tensors

A tensor is the main data structure in PyTorch.

A tensor can represent:

- A single number.
- A list of numbers.
- A table of numbers.
- A multidimensional collection of numbers.

We can understand tensors through dimensions.

3.1 Scalar

A scalar is a single numerical value.

import torch

x = torch.tensor(10)

print(x)
print(x.shape)

Output:

tensor(10)
torch.Size([])

A scalar has zero dimensions.

3.2 Vector

A vector is a one-dimensional collection of numbers.

x = torch.tensor([10, 20, 30, 40])

print(x)
print(x.shape)

Output:

tensor([10, 20, 30, 40])
torch.Size([4])

3.3 Matrix

A matrix is a two-dimensional collection of numbers arranged in rows and columns.

x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print(x)
print(x.shape)

Output:

tensor([[1, 2, 3],
        [4, 5, 6]])
torch.Size([2, 3])

The shape means:

- 2 rows.
- 3 columns.

3.4 Higher-dimensional tensors

A tensor can have three or more dimensions.

For example:

x = torch.randn(2, 3, 4)

print(x.shape)

Output:

torch.Size([2, 3, 4])

This tensor has three dimensions.

In MiniGPT, we will frequently work with tensors representing batches of token sequences and their embeddings.

---

4. Creating Tensors

PyTorch provides different methods to create tensors.

4.1 torch.tensor()

Creates a tensor from existing data.

x = torch.tensor([1, 2, 3])

print(x)

4.2 torch.zeros()

Creates a tensor filled with zeros.

x = torch.zeros(2, 3)

print(x)

4.3 torch.ones()

Creates a tensor filled with ones.

x = torch.ones(2, 3)

print(x)

4.4 torch.rand()

Creates random values between 0 and 1.

x = torch.rand(2, 3)

print(x)

4.5 torch.randn()

Creates random values from a standard normal distribution.

x = torch.randn(2, 3)

print(x)

4.6 torch.arange()

Creates a sequence of numbers.

x = torch.arange(0, 10)

print(x)

Output:

tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

---

5. Tensor Shape and Data Types

Every tensor has properties such as:

- Shape
- Data type
- Device

Example:

x = torch.tensor([[1, 2], [3, 4]])

print("Shape:", x.shape)
print("Data type:", x.dtype)
print("Device:", x.device)

Common PyTorch data types

Data type| Meaning
torch.float32| 32-bit floating-point numbers
torch.float64| 64-bit floating-point numbers
torch.int32| 32-bit integers
torch.int64| 64-bit integers
torch.bool| Boolean values

Example:

x = torch.tensor([1, 2, 3], dtype=torch.float32)

print(x)
print(x.dtype)

Why does data type matter in MiniGPT?

- Token IDs are generally stored as integers ("torch.long").
- Model weights and embeddings are generally floating-point tensors.
- Loss calculations use floating-point values.

---

6. Tensor Operations

PyTorch supports mathematical operations directly on tensors.

Addition

a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

print(a + b)

Output:

tensor([5, 7, 9])

Subtraction

print(b - a)

Multiplication

print(a * b)

This performs element-wise multiplication.

Division

print(b / a)

Matrix multiplication

Matrix multiplication is especially important for neural networks and attention mechanisms.

a = torch.tensor([
    [1, 2],
    [3, 4]
])

b = torch.tensor([
    [5, 6],
    [7, 8]
])

result = torch.matmul(a, b)

print(result)

You can also use:

result = a @ b

Remember: Element-wise multiplication and matrix multiplication are different operations.

---

7. Indexing and Slicing

We can access individual elements or parts of a tensor.

x = torch.tensor([10, 20, 30, 40, 50])

print(x[0])
print(x[2])
print(x[1:4])

For a two-dimensional tensor:

x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print(x[0])
print(x[1, 2])

Understanding indexing will help us work with token sequences and batches.

---

8. Reshaping Tensors

Reshaping changes the dimensions of a tensor without changing its underlying number of elements.

Using reshape()

x = torch.arange(12)

y = x.reshape(3, 4)

print(y)
print(y.shape)

Output:

tensor([[ 0,  1,  2,  3],
        [ 4,  5,  6,  7],
        [ 8,  9, 10, 11]])

torch.Size([3, 4])

Using view()

y = x.view(3, 4)

"view()" works when the tensor's memory layout is compatible. "reshape()" can return a view or create a copy when necessary.

Using transpose()

Transpose changes the order of dimensions or swaps two dimensions.

x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

y = x.transpose(0, 1)

print(y)
print(y.shape)

This is useful when preparing tensors for matrix operations.

---

9. Understanding CPU and GPU

PyTorch can perform computations using:

- CPU
- GPU, when supported and available

A GPU can accelerate many deep learning operations.

We should write our code so it works even when a GPU is unavailable.

import torch

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

Move a tensor to the selected device:

x = torch.tensor([1, 2, 3])

x = x.to(device)

print(x.device)

Move a model to the same device:

model = model.to(device)

Important: Model parameters and input tensors must be on compatible devices when performing computations.

---

10. Understanding Autograd

Autograd is PyTorch's automatic differentiation system.

During neural network training, we need gradients to update model parameters.

Calculating all gradients manually would be difficult. Autograd performs this calculation automatically using the computational graph.

Example

import torch

x = torch.tensor(3.0, requires_grad=True)

y = x ** 2

y.backward()

print(x.grad)

Output:

tensor(6.)

Understanding the calculation

We defined:

[
y = x^2
]

The derivative is:

[
\frac{dy}{dx} = 2x
]

When (x = 3):

[
\frac{dy}{dx} = 2 \times 3 = 6
]

PyTorch calculated the gradient automatically.

Important terms

Term| Meaning
requires_grad=True| Requests gradient tracking for a tensor
backward()| Calculates gradients
grad| Stores the calculated gradient
Computational graph| Records operations used to calculate gradients

Autograd is essential for training MiniGPT.

---

11. Understanding Neural Network Modules

PyTorch provides "torch.nn" to build neural network components.

Import it:

import torch.nn as nn

11.1 nn.Module

"nn.Module" is the base class for PyTorch neural network models.

We create our own model by inheriting from it.

import torch
import torch.nn as nn

class SimpleModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.linear = nn.Linear(3, 2)

    def forward(self, x):
        return self.linear(x)


model = SimpleModel()

x = torch.randn(1, 3)

output = model(x)

print(output)

Understanding the code

- "nn.Module": Base class for our model.
- "__init__()": Defines the model's layers.
- "super().__init__()": Initializes the parent class.
- "nn.Linear(3, 2)": Creates a linear layer with 3 input features and 2 output features.
- "forward()": Defines how input data moves through the model.

11.2 nn.Linear()

A linear layer performs a mathematical transformation:

[
y = xW^T + b
]

Where:

- (x) = input
- (W) = weights
- (b) = bias
- (y) = output

Example:

layer = nn.Linear(4, 2)

x = torch.randn(3, 4)

output = layer(x)

print(output.shape)

Output:

torch.Size([3, 2])

There are 3 input samples, each with 4 features. The layer produces 2 output features for each sample.

---

12. Understanding Embeddings

An embedding converts an integer ID into a learned vector representation.

In MiniGPT, our tokenizer converts characters into integer IDs.

For example:

a -> 0
b -> 1
c -> 2

These IDs can be passed into an embedding layer.

import torch
import torch.nn as nn

vocab_size = 10
embedding_dim = 4

embedding = nn.Embedding(vocab_size, embedding_dim)

token_ids = torch.tensor([0, 1, 2])

output = embedding(token_ids)

print(output)
print(output.shape)

Output shape:

torch.Size([3, 4])

This means:

- 3 token IDs were provided.
- Each token is represented by a vector of 4 numbers.

The embedding vectors are learned during training.

Why is this important?

GPT models do not directly process ordinary text as neural network input. Text is converted into token IDs, and those IDs are converted into embeddings.

---

13. Activation Functions

Activation functions introduce non-linearity into neural networks.

Some common activation functions are:

ReLU

[
ReLU(x) = \max(0,x)
]

relu = nn.ReLU()

x = torch.tensor([-2.0, 0.0, 3.0])

print(relu(x))

Output:

tensor([0., 0., 3.])

GELU

GELU is commonly used in Transformer architectures.

gelu = nn.GELU()

x = torch.tensor([-2.0, 0.0, 3.0])

print(gelu(x))

We will study how activation functions are used inside GPT's feed-forward network when implementing the Transformer.

---

14. Loss Functions

A loss function measures how different a model's predictions are from the correct answers.

During training, the model tries to reduce this loss.

CrossEntropyLoss

PyTorch provides:

loss_fn = nn.CrossEntropyLoss()

It is commonly used for classification and next-token prediction.

Example:

import torch
import torch.nn as nn

logits = torch.tensor([
    [2.0, 1.0, 0.1],
    [0.5, 2.5, 1.0]
])

targets = torch.tensor([0, 1])

loss_fn = nn.CrossEntropyLoss()

loss = loss_fn(logits, targets)

print(loss)

What are logits?

Logits are raw model output scores before softmax is applied.

For next-token prediction, the model produces one score for every token in the vocabulary.

CrossEntropyLoss in MiniGPT

Suppose:

- Batch size = B
- Sequence length = T
- Vocabulary size = V

The model's logits have shape:

[B, T, V]

The target token IDs have shape:

[B, T]

For the usual class-index target format, we reshape them before calculating the loss:

logits = torch.randn(2, 4, 10)
targets = torch.randint(0, 10, (2, 4))

B, T, V = logits.shape

loss_fn = nn.CrossEntropyLoss()

loss = loss_fn(
    logits.reshape(B * T, V),
    targets.reshape(B * T)
)

print(loss)

The reshaped logits have shape "[B*T, V]", and the targets have shape "[B*T]".

CrossEntropyLoss receives raw logits, not softmax probabilities.

---

15. Understanding Optimizers

An optimizer updates model parameters using the gradients calculated during backpropagation.

Its goal is to reduce the loss.

PyTorch provides different optimizers:

- SGD
- Adam
- AdamW
- RMSprop

AdamW

AdamW is a commonly used optimizer for Transformer training.

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001
)

Here:

- "model.parameters()" provides the trainable model parameters.
- "lr" means learning rate.
- Learning rate controls the size of parameter updates.

The learning rate is an important hyperparameter. A learning rate that is too high or too low can make training difficult.

---

16. Understanding Dataset and DataLoader

Training a model with the entire dataset at once may require too much memory.

Instead, we divide the dataset into smaller batches.

PyTorch provides:

- "Dataset": Represents a dataset.
- "DataLoader": Loads data in batches.

Example:

import torch
from torch.utils.data import TensorDataset, DataLoader

inputs = torch.arange(20).float().reshape(10, 2)
targets = torch.arange(10)

dataset = TensorDataset(inputs, targets)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

for batch_inputs, batch_targets in loader:
    print(batch_inputs)
    print(batch_targets)

Important terms

Term| Meaning
Dataset| Collection of training examples
Batch| Small group of examples
Batch size| Number of examples in a batch
Shuffle| Changes the order of examples
DataLoader| Provides batches during training

In MiniGPT, we will prepare batches of input token sequences and their corresponding target sequences.

---

17. Understanding Training and Evaluation Modes

PyTorch models have two important modes.

Training mode

model.train()

This tells the model to operate in training mode.

Evaluation mode

model.eval()

This tells the model to operate in evaluation mode.

Some layers, such as dropout and batch normalization, behave differently in these modes.

Important: "model.eval()" does not disable gradient calculation.

To disable gradient tracking during evaluation, use:

with torch.no_grad():
    output = model(x)

This helps avoid unnecessary gradient calculations when we only need predictions.

---

18. Understanding the Training Loop

The training loop is one of the most important parts of deep learning.

A typical training process contains these steps:

1. Pass input data into the model.
2. Get model predictions.
3. Calculate the loss.
4. Clear previous gradients.
5. Calculate new gradients using backpropagation.
6. Update model parameters using the optimizer.

Complete simple training example

This example trains a small neural network on randomly generated data. It demonstrates the training process; it is not our MiniGPT model.

import torch
import torch.nn as nn

# Create sample data
X = torch.randn(100, 3)

# Create sample class labels
y = torch.randint(0, 2, (100,))

# Define a simple neural network
class SimpleClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.layer = nn.Linear(3, 2)

    def forward(self, x):
        return self.layer(x)


# Create model
model = SimpleClassifier()

# Define loss function
loss_fn = nn.CrossEntropyLoss()

# Define optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001
)

# Training loop
for epoch in range(100):

    # Training mode
    model.train()

    # Forward pass
    predictions = model(X)

    # Calculate loss
    loss = loss_fn(predictions, y)

    # Clear old gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update parameters
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch: {epoch + 1}, "
            f"Loss: {loss.item():.4f}"
        )

Understanding the training loop

Code| Purpose
"model.train()"| Enables training mode
"model(X)"| Performs forward propagation
"loss_fn()"| Calculates prediction error
"optimizer.zero_grad()"| Clears old gradients
"loss.backward()"| Calculates gradients
"optimizer.step()"| Updates model parameters
"loss.item()"| Gets the loss as a Python number

Why do we clear gradients?

PyTorch accumulates gradients by default. If we do not clear them before the next backward pass, gradients from previous steps can be added to the new ones.

That is why we call:

optimizer.zero_grad()

before:

loss.backward()

---

19. How PyTorch Fits into MiniGPT

We now understand the basic PyTorch tools required to build our GPT-style model.

MiniGPT component| PyTorch concept
Token IDs| Integer tensors
Token embeddings| "nn.Embedding"
Position embeddings| "nn.Embedding"
Attention calculations| Tensor operations and matrix multiplication
Feed-forward network| "nn.Linear" and activation functions
Model architecture| "nn.Module"
Prediction error| "nn.CrossEntropyLoss"
Gradient calculation| Autograd
Parameter updates| AdamW optimizer
Training batches| Tensor operations and DataLoader

Our upcoming implementation

We will use these concepts to build:

1. Character-level tokenizer.
2. Training and validation data.
3. Input and target sequences.
4. Token embeddings.
5. Positional embeddings.
6. Self-attention.
7. Multi-head attention.
8. Feed-forward network.
9. GPT blocks.
10. Final language-model output layer.
11. Training loop.
12. Text generation.

We will implement and understand each component instead of copying a complete GPT implementation.

---

20. Practice Exercises

Complete these exercises before moving to the next chapter.

Beginner

1. Create a tensor containing numbers from 1 to 10.
2. Create a 3 × 3 tensor filled with zeros.
3. Create a 2 × 4 tensor filled with random numbers.
4. Print the shape and data type of a tensor.
5. Add two tensors.
6. Multiply two tensors element by element.
7. Reshape a tensor containing 12 numbers into a 3 × 4 matrix.

Intermediate

8. Perform matrix multiplication on two 2 × 2 tensors.
9. Create a tensor with "requires_grad=True".
10. Calculate the gradient of (y = x^3) when (x = 2).
11. Create a linear layer with 5 input features and 3 output features.
12. Create an embedding layer with vocabulary size 20 and embedding dimension 8.
13. Calculate CrossEntropyLoss for a small batch of predictions.

Advanced

14. Build a neural network with two linear layers.
15. Add a ReLU activation function between the layers.
16. Train the network using AdamW.
17. Print the loss after every 10 epochs.
18. Run the model in evaluation mode.
19. Explain the difference between "model.eval()" and "torch.no_grad()".

---

21. Chapter Summary

In this chapter, we learned:

- What PyTorch is and why we use it.
- Tensors and their dimensions.
- Creating and manipulating tensors.
- Tensor shapes and data types.
- CPU and GPU handling.
- Matrix multiplication.
- Autograd and gradient calculation.
- Neural network modules.
- Linear layers and embeddings.
- Activation functions.
- Loss functions.
- Optimizers.
- Dataset and DataLoader.
- Training and evaluation modes.
- The complete training loop.

Final takeaway: PyTorch provides the tools to build and train neural networks. We now have the foundation needed to start implementing the components of our own GPT-style model.

---

Official Learning Resources

- "PyTorch Official Website" (https://pytorch.org/)
- "PyTorch Tutorials" (https://docs.pytorch.org/tutorials/)
- "Tensor Documentation" (https://docs.pytorch.org/docs/stable/tensors.html)
- "Autograd Documentation" (https://docs.pytorch.org/docs/stable/notes/autograd.html)
- "Neural Network Documentation" (https://docs.pytorch.org/docs/stable/nn.html)
- "CrossEntropyLoss Documentation" (https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- "AdamW Documentation" (https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
