from pathlib import Path
import torch

# 1. Read the dataset
project_root = Path(__file__).resolve().parent.parent
dataset_path = project_root / "dataset" / "input.txt"

text = dataset_path.read_text(encoding="utf-8")

# 2. Create vocabulary
characters = sorted(set(text))

char_to_id = {
    char: index
    for index, char in enumerate(characters)
}

# 3. Convert text into numbers
encoded_text = [char_to_id[char] for char in text]

# Convert into PyTorch tensor
data = torch.tensor(encoded_text, dtype=torch.long)

# 4. Split dataset into training and validation data
split_index = int(0.9 * len(data))

train_data = data[:split_index]
validation_data = data[split_index:]

# 5. Define parameters
block_size = 8
batch_size = 4

# 6. Generate a batch
def get_batch(data):

    # Random starting positions
    start_positions = torch.randint(
        len(data) - block_size - 1,
        (batch_size,)
    )

    # Create input and target batches
    x = torch.stack([
        data[i:i + block_size]
        for i in start_positions
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in start_positions
    ])

    return x, y


# 7. Test the batch
x, y = get_batch(train_data)

print("Input shape:", x.shape)
print("Target shape:", y.shape)

print("\nInput batch:")
print(x)

print("\nTarget batch:")
print(y)
