import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import wandb
import numpy as np

def bar_compare_kfac(run_paths, labels=None, output_file="kfac_bar_comparison.png"):
    """
    Pulls SaberKFAC diagnostics and creates an aggregate bar chart comparison.
    Supports dual-stage diagnostics (raw vs annealed) by grouping them.
    """
    api = wandb.Api()
    summary_stats = []
    
    if labels is None:
        labels = [path.split('/')[-1] for path in run_paths]

    metrics_to_collect = ['kappa', 'log_det_delta', 'reff', 'k_star']

    for run_path, label in zip(run_paths, labels):
        print(f"Fetching data for {label} ({run_path})...")
        try:
            run = api.run(run_path)
            history = run.history()
            
            if history.empty:
                print(f"Warning: Run {label} history is empty.")
                continue

            # Check for suffixes
            suffixes = ['_raw', '_annealed']
            found_any_suffix = any(any(s in c for c in history.columns) for s in suffixes)
            active_suffixes = suffixes if found_any_suffix else ['']

            for suffix in active_suffixes:
                stats = {'label': f"{label} ({suffix.strip('_')})" if suffix else label}
                has_any_metric = False
                for m in metrics_to_collect:
                    cols = [c for c in history.columns if suffix in c and c.endswith(f"/{m}")]
                    if cols:
                        has_any_metric = True
                        if m == 'log_det_delta':
                            stats[m] = history[cols].fillna(0).abs().max().max()
                        else:
                            stats[m] = history[cols].mean().mean()
                    else:
                        stats[m] = 0
                
                if has_any_metric:
                    summary_stats.append(stats)
            
        except Exception as e:
            print(f"Error fetching run {run_path}: {e}")

    if not summary_stats:
        print("Error: No data fetched from any runs.")
        return

    df = pd.DataFrame(summary_stats)
    
    # Plotting
    print(f"Generating bar charts and saving to {output_file}...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    titles = {
        'kappa': 'Mean Condition Number (κ)',
        'log_det_delta': 'Max |Δlogdet| (Worst Spike)',
        'reff': 'Mean Effective Rank',
        'k_star': 'Mean Condensation (k*)'
    }
    
    colors = plt.cm.tab20(np.linspace(0, 1, len(df)))

    for i, m in enumerate(metrics_to_collect):
        bars = axes[i].bar(df['label'], df[m], color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
        axes[i].set_title(titles[m], fontsize=14, fontweight='bold', pad=15)
        axes[i].set_ylabel('Value', fontweight='semibold')
        axes[i].grid(True, axis='y', linestyle='--', alpha=0.6)
        plt.setp(axes[i].get_xticklabels(), rotation=45, ha='right')
        
        if m == 'kappa':
            axes[i].set_yscale('log')
            axes[i].set_ylabel('Value (Log Scale)', fontweight='semibold')

        for bar in bars:
            height = bar.get_height()
            label_val = f'{height:.1e}' if height > 1000 or (height < 0.01 and height > 0) else f'{height:.2f}'
            axes[i].text(bar.get_x() + bar.get_width()/2., height,
                    label_val, ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout(pad=4.0)
    plt.savefig(output_file, bbox_inches='tight')
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bar Chart Comparison for SABER-KFAC Diagnostics (Supporting Raw/Annealed)")
    parser.add_argument("run_paths", nargs='+', help="W&B run paths")
    parser.add_argument("--labels", nargs='+', help="Custom labels for the runs")
    parser.add_argument("--out", type=str, default="kfac_bar_comparison_dual.png", help="Output filename")
    
    args = parser.parse_args()
    bar_compare_kfac(args.run_paths, args.labels, args.out)
