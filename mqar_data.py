import random


def make_example(rng):
    keys = rng.sample(range(1, 65), 16)
    values = rng.sample(range(65, 129), 16)

    tokens = [0] * 256
    targets = [-100] * 256
    distances = [0] * 256

    # Store the 16 key-value pairs in the first 32 positions.
    for i, (key, value) in enumerate(zip(keys, values)):
        tokens[2 * i] = key
        tokens[2 * i + 1] = value

    # Ask about eight different keys at different positions.
    pair_indices = rng.sample(range(16), 8)
    query_positions = sorted(rng.sample(range(32, 256), 8))

    for pair_index, query_position in zip(pair_indices, query_positions):
        value_position = 2 * pair_index + 1
        tokens[query_position] = keys[pair_index]
        targets[query_position] = values[pair_index]
        distances[query_position] = query_position - value_position - 1

    return tokens, targets, distances


if __name__ == "__main__":
    tokens, targets, distances = make_example(random.Random(42))
    query_positions = [i for i, target in enumerate(targets) if target != -100]

    print(f"Sequence length: {len(tokens)}")
    print(f"Number of queries: {len(query_positions)}")

    for i in query_positions:
        print(f"Key: {tokens[i]} | Answer: {targets[i]} | Distance: {distances[i]}")