"""Export total weighted training loss and validation/test Macro-F1."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def save_figure(figure, path):
    temporary = path.with_suffix(".tmp.png")
    figure.savefig(temporary, dpi=140)
    temporary.replace(path)
    plt.close(figure)


def write_training_curves(output, history, best_epoch):
    epochs = [record["epoch"] for record in history]
    best = history[best_epoch - 1]
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axis.plot(epochs, [row["val"]["macro_f1"] for row in history], label="Validation", marker=".")
    note = f"Selected epoch {best_epoch}\nValidation {best['val']['macro_f1']:.4f}"
    test_history = [row for row in history if "test" in row]
    if test_history:
        axis.plot(
            [row["epoch"] for row in test_history],
            [row["test"]["macro_f1"] for row in test_history],
            label="Test (observational)",
            marker=".",
        )
        peak = max(test_history, key=lambda row: row["test"]["macro_f1"])
        if "test" in best:
            note += f"\nTest at selection {best['test']['macro_f1']:.4f}"
        note += f"\nTest max (observed) {peak['test']['macro_f1']:.4f} at epoch {peak['epoch']}"
    axis.axvline(best_epoch, color="black", linestyle=":", linewidth=1)
    axis.text(0.02, 0.98, note, transform=axis.transAxes, fontsize=8, va="top")
    axis.set(xlabel="Epoch", ylabel="Fused Macro-F1", ylim=(0, 1))
    axis.legend(loc="lower right")
    save_figure(figure, output / "macro_f1.png")

    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axis.plot(epochs, [row["train"]["loss"] for row in history], marker=".")
    axis.set(xlabel="Epoch", ylabel="Total weighted loss", title="Training loss (unresampled)")
    save_figure(figure, output / "train_loss.png")
