import random
from statistics import mean, stdev

import torch
from torch.nn import functional as F

from mqar_batch import make_batch
from mqar_compare import make_model_pair


DEVICE = "cuda"
BATCH_SIZE = 8
TRAIN_STEPS = 2000
TEST_BATCHES = 32
TRAIN_SEEDS = (42, 43, 44)
TEST_SEED = 100_002
MODEL_NAMES = ("Baseline", "Proposed")
METRICS = ("Overall", "Nearby", "Distant")


def train_step(model, optimizer, tokens, answers, query_mask):
    optimizer.zero_grad()
    logits = model(tokens)[query_mask]
    loss = F.cross_entropy(logits, answers)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(models):
    for model in models:
        model.eval()

    # Recreate the same held-out test set for every training seed.
    test_rng = random.Random(TEST_SEED)
    distances = []
    correct_by_model = [[], []]

    for _ in range(TEST_BATCHES):
        tokens, targets, batch_distances = make_batch(
            BATCH_SIZE, test_rng, DEVICE
        )
        query_mask = targets != -100
        answers = targets[query_mask]
        distances.append(batch_distances[query_mask])

        for model, scores in zip(models, correct_by_model):
            predictions = model(tokens)[query_mask].argmax(dim=-1)
            scores.append(predictions == answers)

    # Rank queries by distance, using test order to break ties.
    order = torch.argsort(torch.cat(distances), stable=True)
    quarter = order.numel() // 4

    results = {}
    for name, scores in zip(MODEL_NAMES, correct_by_model):
        correct = torch.cat(scores).float()
        results[name] = {
            "Overall": 100 * correct.mean().item(),
            "Nearby": 100 * correct[order[:quarter]].mean().item(),
            "Distant": 100 * correct[order[-quarter:]].mean().item(),
        }

    print(f"\nTest questions: {order.numel()}")
    for name, scores in results.items():
        print(
            f"{name:8s} | Overall: {scores['Overall']:.2f}%"
            f" | Nearby: {scores['Nearby']:.2f}%"
            f" | Distant: {scores['Distant']:.2f}%",
            flush=True,
        )

    return results


def run_seed(seed):
    print(f"\n=== Seed {seed} ===", flush=True)

    models = make_model_pair(seed, DEVICE)
    optimizers = [
        torch.optim.AdamW(model.parameters(), lr=0.001)
        for model in models
    ]
    train_rng = random.Random(seed)

    for step in range(1, TRAIN_STEPS + 1):
        tokens, targets, _ = make_batch(BATCH_SIZE, train_rng, DEVICE)
        query_mask = targets != -100
        answers = targets[query_mask]

        # Both models train on the exact same batch.
        baseline_loss, proposed_loss = [
            train_step(model, optimizer, tokens, answers, query_mask)
            for model, optimizer in zip(models, optimizers)
        ]

        if step == 1 or step % 200 == 0:
            print(
                f"Step {step:4d} | Baseline loss: {baseline_loss:.4f}"
                f" | Proposed loss: {proposed_loss:.4f}",
                flush=True,
            )

    return evaluate(models)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run with the project's .venv Python.")

    all_results = [run_seed(seed) for seed in TRAIN_SEEDS]

    print("\n=== Final summary: mean +/- sample SD ===")
    for name in MODEL_NAMES:
        cells = []
        for metric in METRICS:
            scores = [result[name][metric] for result in all_results]
            cells.append(f"{metric}: {mean(scores):.2f}% +/- {stdev(scores):.2f} pp")
        print(f"{name:8s} | " + " | ".join(cells))

    distant_differences = [
        result["Proposed"]["Distant"] - result["Baseline"]["Distant"]
        for result in all_results
    ]
    print(
        f"Paired distant difference (Proposed - Baseline): "
        f"{mean(distant_differences):+.2f} +/- {stdev(distant_differences):.2f} pp"
    )


if __name__ == "__main__":
    main()