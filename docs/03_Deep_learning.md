# Chapter 3: Deep Learning Fundamentals

## 1. What is Deep Learning?

Deep Learning (DL) is a subset of Machine Learning that uses artificial neural networks with multiple layers to learn complex patterns from data.

It is inspired by the way biological neurons communicate, although artificial neural networks are mathematical and computational models rather than exact copies of the human brain.

Deep Learning is widely used in:

- Image recognition
- Speech recognition
- Natural Language Processing (NLP)
- Generative AI
- Large Language Models (LLMs)
- Autonomous systems

### Example

Consider an image classification system.

We provide an image of a cat to a deep learning model.

The model learns visual patterns such as:
- Edges
- Shapes
- Textures
- Object features

It uses these learned patterns to predict that the image contains a cat.

## 2. How Does Deep Learning Work?

Deep Learning models learn by passing data through multiple layers of a neural network.

Basic workflow:

1. Collect training data.
2. Preprocess the data.
3. Pass input data into the neural network.
4. Calculate predictions.
5. Compare predictions with expected outputs.
6. Calculate the loss.
7. Update model parameters using backpropagation and an optimization algorithm.
8. Repeat the process to improve performance.

```text
       INPUT DATA
            |
            v
       INPUT LAYER
            |
            v
      HIDDEN LAYERS
            |
            v
       OUTPUT LAYER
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
```

## 3. Artificial Neural Networks

An Artificial Neural Network (ANN) is a computational model made up of interconnected units called artificial neurons.

These neurons are organized into layers.

A basic neural network contains:

### 3.1 Input Layer

The input layer receives data from the dataset.

Example:

For a house price prediction model, the input features could be:

- House size
- Number of bedrooms
- Location

### 3.2 Hidden Layers

Hidden layers process information and learn patterns from the input data.

A network can contain one or multiple hidden layers.

Deep learning models generally use multiple layers to learn increasingly complex representations.

### 3.3 Output Layer

The output layer produces the model's final prediction.

Example:

A house price prediction model might output:

`₹75,00,000`

## 4. Artificial Neuron

An artificial neuron receives inputs, multiplies them by weights, adds a bias, and applies an activation function.

Mathematical representation:

```text
z = (w1*x1) + (w2*x2) + ... + (wn*xn) + b

output = activation(z)
```

Where:

- `x` = Input values
- `w` = Weights
- `b` = Bias
- `z` = Weighted sum
- `activation` = Activation function

### What are Weights?

Weights determine how strongly each input influences a neuron's output.

### What is Bias?

Bias is an additional learnable value that helps a neuron adjust its output.

The model learns weights and biases during training.

## 5. Activation Functions

An activation function transforms a neuron's weighted input into an output.

It introduces non-linearity, allowing neural networks to learn complex patterns.

Important activation functions:

### 5.1 ReLU

ReLU stands for Rectified Linear Unit.

Formula:

```text
ReLU(x) = max(0, x)
```

Behavior:

- If input is positive, return the input.
- If input is negative, return zero.

ReLU is commonly used in hidden layers.

### 5.2 Sigmoid

Formula:

```text
Sigmoid(x) = 1 / (1 + e^(-x))
```

It converts values into a range between 0 and 1.

It is commonly used in binary classification output layers.

### 5.3 Tanh

Tanh converts values into a range between -1 and 1.

It is another non-linear activation function.

### 5.4 Softmax

Softmax converts a collection of scores into probabilities that sum to 1.

It is commonly used for multi-class classification.

It will also be important when understanding how GPT converts output scores into probabilities for the next token.

## 6. Forward Propagation

Forward propagation is the process of passing input data through a neural network to generate a prediction.

Steps:

1. Input data enters the network.
2. Each neuron calculates a weighted sum.
3. An activation function is applied.
4. Information moves through the hidden layers.
5. The output layer produces a prediction.

Example:

```text
Input → Hidden Layer 1 → Hidden Layer 2 → Output
```

## 7. Loss Function

A loss function measures the difference between a model's prediction and the expected output.

A lower loss generally indicates that the model's predictions are closer to the target values.

Common loss functions:

| Loss Function | Common Use |
|---|---|
| Mean Squared Error (MSE) | Regression |
| Binary Cross-Entropy | Binary classification |
| Categorical Cross-Entropy | Multi-class classification |
| Cross-Entropy Loss | Language modelling and classification |

For MiniGPT, we will use cross-entropy loss to measure how well the model predicts the next token.

## 8. Backpropagation

Backpropagation is an algorithm used to calculate how changes in model parameters affect the loss.

It uses the chain rule of calculus to calculate gradients.

These gradients help the optimizer determine how to update weights and biases to reduce the loss.

Basic process:

1. Perform forward propagation.
2. Calculate the loss.
3. Calculate gradients using backpropagation.
4. Update parameters using an optimizer.
5. Repeat training.

## 9. Gradient Descent

Gradient Descent is an optimization method used to reduce the model's loss.

It updates model parameters in the direction that reduces the loss.

Basic update equation:

```text
new_parameter = old_parameter - learning_rate * gradient
```

### Learning Rate

The learning rate controls how large each parameter update is.

- Too high: Training may become unstable.
- Too low: Training may take a long time.

## 10. Types of Deep Learning Networks

Different
