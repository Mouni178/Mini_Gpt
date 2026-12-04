from pathlib import Path


class CharacterTokenizer:

    def __init__(self, text):
        # Get all unique characters
        characters = sorted(set(text))

        # Create vocabulary
        self.vocab_size = len(characters)

        # Character to number
        self.char_to_id = {
            char: index
            for index, char in enumerate(characters)
        }

        # Number to character
        self.id_to_char = {
            index: char
            for index, char in enumerate(characters)
        }

    # Convert text into numbers
    def encode(self, text):
        return [self.char_to_id[char] for char in text]

    # Convert numbers back into text
    def decode(self, token_ids):
        return "".join(
            self.id_to_char[token_id]
            for token_id in token_ids
        )


if __name__ == "__main__":

    # Locate the dataset
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "dataset" / "input.txt"

    # Read dataset
    text = dataset_path.read_text(encoding="utf-8")

    # Create tokenizer
    tokenizer = CharacterTokenizer(text)

    # Take a sample from the dataset
    sample = text[:50]

    # Encode and decode
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    # Display results
    print("Vocabulary size:", tokenizer.vocab_size)
    print("\nOriginal text:", sample)
    print("\nEncoded text:", encoded)
    print("\nDecoded text:", decoded)

    print("\nSuccess:", sample == decoded)
