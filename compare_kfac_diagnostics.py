import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import wandb

def compare_kfac_diagnostics(run_paths, labels=None, output_file="kfac_comparison_dual.png"):
    """
    Pulls SaberKFAC diagnostics from multiple W&B runs and overlays them.
    Supports dual-stage diagnostics (raw vs annealed) and legacy names.
    """
    api = wandb.Api()
    all_data = [] # List of (run_df, suffix, label, color)
    
    if labels is None:
        labels = [path.split('/')[-1] for path in run_paths]

    color_palette = plt.cm.tab10.colors
    color_idx = 0

    for run_path, label in zip(run_paths, labels):
        print(f"Fetching data for {label} ({run_path})...")
        try:
            run = api.run(run_path)
            history = run.history()
            
            if history.empty:
                print(f"Warning: Run {label} history is empty.")
                continue

            # Suffixes to try
            suffixes = ['_raw', '_annealed', '']
            found_any_in_run = False

            for suffix in suffixes:
                # Skip legacy if we already found suffixed versions
                if not suffix and found_any_in_run: continue
                
                m_keys = ['kappa', 'log_det_delta', 'reff', 'k_star']
                run_summary = pd.DataFrame({'step': history['step'] if 'step' in history.columns else history.index})
                
                has_data = False
                for m_key in m_keys:
                    if suffix:
                        cols = [c for c in history.columns if suffix in c and c.endswith(f"/{m_key}")]
                    else:
                        # Legacy no-suffix match
                        cols = [c for c in history.columns if "/A/" in c or "/G/" in c]
                        cols = [c for c in cols if c.endswith(f"/{m_key}") and "_raw" not in c and "_annealed" not in c]

                    if cols:
                        has_data = True
                        if m_key == 'log_det_delta':
                            run_summary[f'val_{m_key}'] = history[cols].fillna(0).abs().max(axis=1)
                        else:
                            run_summary[f'val_{m_key}'] = history[cols].mean(axis=1).ffill()
                
                if has_data:
                    found_any_in_run = True
                    full_label = f"{label} ({suffix.strip('_')})" if suffix else label
                    line_style = '-' if 'annealed' in suffix or not suffix else '--'
                    all_data.append({
                        'df': run_summary,
                        'label': full_label,
                        'color': color_palette[color_idx % 10],
                        'ls': line_style
                    })
            
            color_idx += 1
            
        except Exception as e:
            print(f"Error fetching run {run_path}: {e}")

    if not all_data:
        print("Error: No data fetched from any runs.")
        return

    # Plotting
    print(f"Generating comparative plots and saving to {output_file}...")
    fig, axes = plt.subplots(4, 1, figsize=(11, 16), sharex=True)
    
    metrics = [
        ('val_kappa', 'Mean κ (Condition #)', 'Conditioning Comparison'),
        ('val_log_det_delta', 'Max |Δlogdet|', 'Spike Detector (Curvature Stability)'),
        ('val_reff', 'Mean r_eff', 'Spectral Diversity (Effective Rank)'),
        ('val_k_star', 'Mean k*', 'Condensation Rank')
    ]

    for i, (col, ylabel, title) in enumerate(metrics):
        for entry in all_data:
            if col in entry['df'].columns:
                axes[i].plot(
                    entry['df']['step'], 
                    entry['df'][col], 
                    label=entry['label'], 
                    color=entry['color'], 
                    lw=2, 
                    ls=entry['ls'],
                    alpha=0.8
                )
        
        axes[i].set_ylabel(ylabel, fontweight='semibold')
        axes[i].set_title(title, fontsize=13, fontweight='bold', pad=10)
        axes[i].grid(True, which='both', linestyle='--', alpha=0.5)
        axes[i].legend(loc='upper right', fontsize='small')
        
        if 'kappa' in col:
            axes[i].set_yscale('log')

    axes[3].set_xlabel('Training Step')
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare SABER-KFAC Diagnostics across runs.")
    parser.add_argument("run_paths", nargs='+', help="W&B run paths")
    parser.add_argument("--labels", nargs='+', help="Custom labels for the runs")
    parser.add_argument("--out", type=str, default="kfac_comparison_dual.png", help="Output filename")
    
    args = parser.parse_args()
    compare_kfac_diagnostics(args.run_paths, args.labels, args.out)
