# Chapter 4: Neural Networks Fundamentals

## 1. What is an Artificial Neural Network?

An Artificial Neural Network (ANN) is a computational model inspired by the way biological neurons process information.

It consists of interconnected artificial neurons organized into layers.

Neural networks learn patterns from data by adjusting their weights and biases during training.

They are used in:

- Image recognition
- Speech recognition
- Natural Language Processing
- Recommendation systems
- Generative AI
- Large Language Models

## 2. Structure of a Neural Network

A basic neural network consists of three types of layers:

### 2.1 Input Layer

The input layer receives the features from the dataset.

Example:

For a house price prediction model:

- House size
- Number of bedrooms
- Number of bathrooms

### 2.2 Hidden Layer

Hidden layers process the input data and learn patterns.

A neural network can contain multiple hidden layers.

Each layer transforms the information before passing it to the next layer.

### 2.3 Output Layer

The output layer produces the final prediction.

Example:

A house price prediction model may produce an estimated price of ₹75,00,000.

## 3. What is an Artificial Neuron?

An artificial neuron is a basic computational unit of a neural network.

It receives inputs, multiplies them by weights, adds a bias, and applies an activation function.

Mathematical representation:

```text
z = w1*x1 + w2*x2 + ... + wn*xn + b

output = activation(z)
```

Where:

- `x` = Input values
- `w` = Weights
- `b` = Bias
- `z` = Weighted sum
- `activation` = Activation function

## 4. Understanding Weights and Biases

### Weights

Weights determine how much influence each input has on a neuron's output.

A larger weight means that the corresponding input has a stronger influence, depending on its value and sign.

### Bias

Bias is an additional learnable parameter added to the weighted sum.

It allows the neuron to adjust its output independently of the input values.

Both weights and biases are learned during training.

## 5. Activation Functions

Activation functions introduce non-linearity into neural networks.

Without suitable non-linear activation functions, stacking multiple linear layers would still behave like a single linear transformation.

Important activation functions:

| Function | Purpose |
|---|---|
| ReLU | Commonly used in hidden layers |
| Sigmoid | Maps values between 0 and 1 |
| Tanh | Maps values between -1 and 1 |
| Softmax | Converts scores into probabilities that sum to 1 |

### ReLU

```text
ReLU(x) = max(0, x)
```

### Sigmoid

```text
Sigmoid(x) = 1 / (1 + e^(-x))
```

### Softmax

Softmax converts a vector of scores into a probability distribution.

It is important for understanding how a GPT model produces probabilities for possible next tokens.

## 6. Forward Propagation

Forward propagation is the process of passing input data through a neural network to generate an output.

Steps:

1. Input data enters the input layer.
2. Each neuron calculates a weighted sum.
3. An activation function is applied.
4. The result moves through the hidden layers.
5. The output layer generates a prediction.

```text
Input → Hidden Layer 1 → Hidden Layer 2 → Output
```

## 7. Loss Function

A loss function measures how different the model's prediction is from the expected output.

Examples:

- Mean Squared Error (MSE)
- Binary Cross-Entropy
- Categorical Cross-Entropy

For MiniGPT, we will use cross-entropy loss to measure how well the model predicts the next token.

## 8. Backpropagation

Backpropagation calculates gradients that show how model parameters affect the loss.

It uses the chain rule of calculus to calculate these gradients.

The gradients are then used by an optimizer to update the model's parameters.

Basic process:

1. Perform forward propagation.
2. Calculate the loss.
3. Calculate gradients using backpropagation.
4. Update weights and biases.
5. Repeat the training process.

## 9. Gradient Descent

Gradient Descent is an optimization algorithm used to reduce the loss.

It updates parameters in the direction that reduces the loss.

Update equation:

```text
new_parameter = old_parameter - learning_rate * gradient
```

The learning rate controls the size of each update.

- A very high learning rate can make training unstable.
- A very low learning rate can make training slow.

## 10. Types of Neural Networks

### 10.1 Feedforward Neural Network

Information moves from input to output without cyclic connections.

Common applications:

- Classification
- Regression

### 10.2 Convolutional Neural Network (CNN)

CNNs are commonly used to process image and visual data.

Applications:

- Image classification
- Object detection
- Facial recognition

### 10.3 Recurrent Neural Network (RNN)

RNNs are designed to process sequential data.

They maintain information from previous steps using a hidden state.

Applications:

- Time-series prediction
- Sequence modelling
- Earlier language modelling systems

### 10.4 Transformer Network

Transformers use attention mechanisms to process relationships between tokens in a sequence.

They are widely used in modern NLP and Large Language Models.

GPT uses a decoder-only Transformer architecture.

## 11. Training a Neural Network

Training is the process of teaching a neural network to learn patterns from data.

Important terms:

| Term | Meaning |
|---|---|
| Epoch | One complete pass through the training dataset |
| Batch | A group of training examples processed together |
| Batch Size | Number of examples in one batch |
| Iteration | One parameter-update step |
| Learning Rate | Controls the size of parameter updates |
| Optimizer | Algorithm used to update model parameters |
| Loss | Measures prediction error |

### Basic Training Workflow

```text
       TRAINING DATA
             |
             v
      FORWARD PROPAGATION
             |
             v
        PREDICTION
             |
             v
       LOSS CALCULATION
             |
             v
       BACKPROPAGATION
             |
             v
       PARAMETER UPDATE
             |
             v
        REPEAT TRAINING
```

## 12. Mini Neural Network Example Using Python

The following example demonstrates how to create a simple neural network using PyTorch.

```python
import torch
import torch.nn as nn

# Create a simple neural network
class SimpleNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 4),
            nn.ReLU(),
            nn.Linear(4, 1)
        )

    def forward(self, x):
        return self.network(x)


# Create the model
model = SimpleNetwork()

# Create sample input
input_data = torch.tensor([[2.0, 3.0]])

# Generate prediction
output = model(input_data)

print("Prediction:", output)
```

### Understanding the Code

- `nn.Module`: Base class for PyTorch neural network models.
- `nn.Linear(2, 4)`: Creates a layer with 2 input features and 4 output features.
- `nn.ReLU()`: Applies the ReLU activation function.
- `nn.Linear(4, 1)`: Creates an output layer with 1 output.
- `forward()`: Defines how input data moves through the network.

This example performs a forward pass only. It does not train the network.

## 13. Connection to MiniGPT

Neural networks are the foundation of our MiniGPT project.

Our GPT-style model will use neural network components to learn patterns in text.

Important connections:

1. Token IDs will be converted into numerical embeddings.
2. Embeddings will be processed by Transformer layers.
3. Attention mechanisms will help the model understand relationships between tokens.
4. The output layer will generate scores for possible next tokens.
5. Cross-entropy loss will measure prediction error.
6. Backpropagation will calculate gradients.
7. An optimizer will update model parameters.

## 14. Chapter Summary

Artificial Neural Networks consist of interconnected neurons organized into layers.

Important concepts:

- Input, hidden and output layers
- Artificial neurons
- Weights and biases
- Activation functions
- Forward propagation
- Loss functions
- Backpropagation
- Gradient Descent
- Training, epochs and batches

These concepts form the foundation for understanding Transformer architectures and GPT models.
