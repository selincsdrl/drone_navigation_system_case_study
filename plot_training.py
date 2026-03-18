"""
Training Curves Plotter
-----------------------
Reads VecMonitor CSV files and plots training metrics.

Fixes applied:
  1. Episodes sorted by timestamp — correct chronological order across parallel envs
  2. Eval CSVs excluded — only train*.monitor.csv files used
  3. Streaming CSV reader — handles large log files without loading into memory
  4. is_rate flag in panel config — explicit, not string-based detection
  5. np.convolve rolling mean — O(N) instead of O(N×window)
  6. is_success flag support — reads exact success from env if available

Usage:
    python plot_training.py                  # latest run
    python plot_training.py --run <name>     # specific run
    python plot_training.py --compare        # all runs side by side
    python plot_training.py --window 50      # smaller smoothing window
"""

import os
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ── CSV reader ────────────────────────────────────────────────────────────────

def read_monitor_csv(csv_path):
    """
    Stream-read SB3 VecMonitor CSV.
    Format: line 0 = comment, line 1 = headers, then r,l,t[,is_success] rows.
    Returns list of (time, reward, length, is_success_or_None) tuples.
    """
    episodes = []
    with open(csv_path, "r") as f:
        for i, line in enumerate(f):
            if i < 2:          # skip comment + header
                continue
            line = line.strip()
            if not line:
                continue
            try:
                parts = line.split(",")
                r = float(parts[0])
                l = float(parts[1])
                t = float(parts[2])
                # is_success written by env if info["is_success"] is set
                s = parts[3].strip() if len(parts) > 3 else None
                # Handle "True", "False", "1", "0" — all valid VecMonitor formats
                is_success = s.lower() in ("true", "1") if s is not None else None
                episodes.append((t, r, l, is_success))
            except (ValueError, IndexError):
                continue
    return episodes


def find_train_csvs(directory):
    """
    Find only training monitor CSVs — exclude eval files.
    Avoids corrupting curves by mixing training and evaluation episodes.
    """
    all_csvs = glob.glob(os.path.join(directory, "**", "*.monitor.csv"), recursive=True)
    return [p for p in all_csvs if "train" in os.path.basename(p)]


def load_sorted_episodes(csvs):
    """
    Merge episodes from multiple parallel env CSVs and sort by timestamp.
    Without sorting, extending lists sequentially destroys chronological order:
      env0: [1,2,3,4] + env1: [1,2,3,4] → [1,2,3,4,1,2,3,4]  ← wrong
    Sorted by t gives correct interleaved order across parallel envs.
    """
    all_episodes = []
    for csv in csvs:
        try:
            all_episodes.extend(read_monitor_csv(csv))
        except Exception as e:
            print(f"  Skipping {csv}: {e}")

    all_episodes.sort(key=lambda x: x[0])   # sort by timestamp

    times      = [e[0] for e in all_episodes]
    rewards    = [e[1] for e in all_episodes]
    lengths    = [e[2] for e in all_episodes]
    is_success = [e[3] for e in all_episodes]
    return times, rewards, lengths, is_success


# ── Rolling mean ──────────────────────────────────────────────────────────────

def rolling(values, window=100):
    """
    O(N) rolling mean via np.convolve.
    Pads the start so output length matches input length.
    """
    arr    = np.array(values, dtype=float)
    kernel = np.ones(window) / window
    full   = np.convolve(arr, kernel, mode="full")[:len(arr)]
    # Correct edge normalization for first (window-1) elements
    for i in range(min(window - 1, len(arr))):
        full[i] = arr[:i+1].mean()
    return full


# ── Outcome estimation ────────────────────────────────────────────────────────

def get_outcomes(lengths, is_success_flags, max_steps=1000, collision_thresh=50):
    """
    Determine success/collision per episode.
    Prefers exact is_success flag from environment if available.
    Falls back to length-based heuristic with explicit warning.
    Note: heuristic is unreliable — fast successes and late collisions
    can both produce mid-length episodes. Use is_success flag when possible.
    """
    has_exact = any(s is not None for s in is_success_flags)

    if has_exact:
        # Three mutually exclusive outcomes:
        #   success  → is_success is True
        #   timeout  → is_success is not True AND length >= max_steps
        #   collision → is_success is not True AND length < max_steps
        successes  = [1 if s is True else 0
                      for s in is_success_flags]
        collisions = [1 if (s is not True and l < max_steps) else 0
                      for s, l in zip(is_success_flags, lengths)]
    else:
        print("  Warning: no is_success flag found in CSV — using length heuristic.")
        print("  Set info['is_success'] = True in env for exact tracking.")
        successes  = [1 if (l < max_steps and l >= collision_thresh) else 0
                      for l in lengths]
        collisions = [1 if l < collision_thresh else 0 for l in lengths]

    return successes, collisions


# ── Single run plot ───────────────────────────────────────────────────────────

def plot_run(log_dir, run_name=None, save_path=None, window=100):
    csvs = find_train_csvs(log_dir)
    if not csvs:
        parent = os.path.dirname(log_dir.rstrip("/"))
        csvs = find_train_csvs(parent)
    if not csvs:
        print(f"No train monitor CSV files found in: {log_dir}")
        return

    times, rewards, lengths, is_success = load_sorted_episodes(csvs)

    if not rewards:
        print("No episode data found.")
        return

    n        = len(rewards)
    episodes = np.arange(n)

    successes, collisions = get_outcomes(lengths, is_success)

    rew_mean  = rolling(rewards,    window)
    len_mean  = rolling(lengths,    window)
    succ_rate = rolling(successes,  window)
    coll_rate = rolling(collisions, window)

    print(f"\nEpisodes:               {n}")
    print(f"ep_rew_mean  (last 100):{np.mean(rewards[-100:]):.2f}")
    print(f"ep_len_mean  (last 100):{np.mean(lengths[-100:]):.1f}")
    print(f"success_rate (last 100):{np.mean(successes[-100:]):.1%}")
    print(f"collision_rate(last 100):{np.mean(collisions[-100:]):.1%}")

    # Panel config — is_rate is explicit flag, not string detection
    panels = [
        (0, 0, rew_mean,  rewards,   "ep_rew_mean",         "Reward", False, "steelblue"),
        (0, 1, len_mean,  lengths,   "ep_len_mean",         "Steps",  False, "coral"),
        (1, 0, succ_rate, None,      "swarm/success_rate",  "Rate",   True,  "seagreen"),
        (1, 1, coll_rate, None,      "swarm/collision_rate","Rate",   True,  "tomato"),
    ]

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f"Training Metrics — {run_name or 'latest'}\n"
                 f"(rolling window = {window} episodes)",
                 fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    for row, col, rolling_vals, raw_vals, title, ylabel, is_rate, color in panels:
        ax = fig.add_subplot(gs[row, col])

        if raw_vals is not None:
            ax.plot(episodes, raw_vals, alpha=0.15, color=color, linewidth=0.6)

        ax.plot(episodes, rolling_vals, color=color, linewidth=2.0,
                label=f"Rolling {window}-ep mean")

        if is_rate:
            ax.set_ylim(-0.05, 1.05)
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda v, _: f"{v:.0%}")
            )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Episode", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved: {save_path}")
    plt.show()
    plt.close()


# ── Comparison plot ───────────────────────────────────────────────────────────

def plot_comparison(log_dir, save_path=None, window=100):
    run_dirs = sorted([
        d for d in glob.glob(os.path.join(log_dir, "*/"))
        if os.path.isdir(d)
    ])
    if not run_dirs:
        print(f"No run directories found in {log_dir}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"Training Comparison  (rolling {window}-ep mean)",
                 fontsize=13, fontweight="bold")
    colors = plt.cm.tab10(np.linspace(0, 1, len(run_dirs)))

    for i, run_dir in enumerate(run_dirs):
        run_name = os.path.basename(run_dir.rstrip("/"))
        csvs = find_train_csvs(run_dir)
        if not csvs:
            continue

        _, rewards, lengths, _ = load_sorted_episodes(csvs)
        if not rewards:
            continue

        label    = run_name[-35:]
        episodes = np.arange(len(rewards))
        axes[0].plot(episodes, rolling(rewards, window),
                     color=colors[i], linewidth=2, label=label)
        axes[1].plot(episodes, rolling(lengths, window),
                     color=colors[i], linewidth=2, label=label)

    for ax, title, ylabel in zip(
        axes,
        ["ep_rew_mean", "ep_len_mean"],
        ["Reward", "Steps"]
    ):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Episode", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("plots", exist_ok=True)
    out = save_path or "plots/comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Comparison plot saved: {out}")
    plt.show()
    plt.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--run",     type=str, default=None,
                        help="Specific run name (subfolder of log_dir)")
    parser.add_argument("--compare", action="store_true",
                        help="Compare all runs")
    parser.add_argument("--window",  type=int, default=100,
                        help="Rolling mean window size (default 100)")
    parser.add_argument("--save",    type=str, default=None)
    args = parser.parse_args()

    if args.compare:
        plot_comparison(args.log_dir, save_path=args.save, window=args.window)
    else:
        if args.run:
            run_dir = os.path.join(args.log_dir, args.run)
            if not os.path.isdir(run_dir):
                print(f"Error: run '{args.run}' not found in {args.log_dir}/")
                print(f"Available runs:")
                runs = sorted(glob.glob(os.path.join(args.log_dir, "*/")))
                for r in runs:
                    print(f"  {os.path.basename(r.rstrip('/'))}")
                exit(1)
        else:
            runs = sorted(glob.glob(os.path.join(args.log_dir, "*/")))
            if not runs:
                print(f"No runs found in {args.log_dir}/")
                exit(1)
            run_dir = runs[-1]

        run_name = os.path.basename(run_dir.rstrip("/"))
        save = args.save or f"plots/{run_name}.png"
        os.makedirs("plots", exist_ok=True)
        print(f"Plotting run: {run_name}")
        plot_run(run_dir, run_name=run_name, save_path=save, window=args.window)
