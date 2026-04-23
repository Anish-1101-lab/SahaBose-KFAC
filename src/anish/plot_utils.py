from pathlib import Path

import matplotlib.pyplot as plt


def extract_loss_history(log_history):
    train_steps = []
    train_losses = []
    eval_steps = []
    eval_losses = []

    for entry in log_history or []:
        if "loss" in entry and "eval_loss" not in entry:
            step = entry.get("step")
            loss = entry.get("loss")
            if step is not None and loss is not None:
                train_steps.append(int(step))
                train_losses.append(float(loss))

        if "eval_loss" in entry:
            step = entry.get("step")
            loss = entry.get("eval_loss")
            if step is not None and loss is not None:
                eval_steps.append(int(step))
                eval_losses.append(float(loss))

    return {
        "train_steps": train_steps,
        "train_loss": train_losses,
        "eval_steps": eval_steps,
        "eval_loss": eval_losses,
    }


def plot_loss_histories(histories_by_name, save_path, title):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("white")

    plotted = False
    for name, history in histories_by_name.items():
        train_steps = history.get("train_steps", [])
        train_loss = history.get("train_loss", [])
        eval_steps = history.get("eval_steps", [])
        eval_loss = history.get("eval_loss", [])

        if train_steps and train_loss:
            ax.plot(train_steps, train_loss, linewidth=2.0, label=f"{name} train")
            plotted = True

        if eval_steps and eval_loss:
            ax.plot(
                eval_steps,
                eval_loss,
                linestyle="--",
                marker="o",
                markersize=4,
                linewidth=1.5,
                label=f"{name} eval",
            )
            plotted = True

    if not plotted:
        plt.close(fig)
        raise ValueError("No loss history was available to plot.")

    ax.set_title(title)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(save_path)
