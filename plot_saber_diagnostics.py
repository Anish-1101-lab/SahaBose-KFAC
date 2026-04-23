import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import wandb

def plot_saber_diagnostics(run_path, output_file="saber_diagnostics_dual.png"):
    """
    Pulls SaberKFAC diagnostics, aggregates across layers, and compares Raw vs Annealed.
    Falls back to legacy names if suffixes are missing.
    """
    print(f"Connecting to W&B run: {run_path}...")
    api = wandb.Api()
    try:
        run = api.run(run_path)
    except Exception as e:
        print(f"Error: Could not find run '{run_path}'. Details: {e}")
        return

    print("Fetching history...")
    df = run.history()
    if df.empty:
        print("Error: Run history is empty.")
        return

    # Set up plotting
    fig, axes = plt.subplots(4, 1, figsize=(11, 16), sharex=True)
    
    metrics = [
        ('kappa', 'Mean κ (Condition #)', 'Conditioning (Raw vs Annealed)'),
        ('log_det_delta', 'Max |Δlogdet|', 'Spike Detector (Raw vs Annealed)'),
        ('reff', 'Mean r_eff', 'Spectral Diversity (Raw vs Annealed)'),
        ('k_star', 'Mean k*', 'Condensation Rank (Raw vs Annealed)')
    ]

    for i, (m_key, ylabel, title) in enumerate(metrics):
        # We try both new suffixes and the legacy no-suffix format
        found_any = False
        for suffix, label, color in [('_raw', 'Raw Curvature', '#1f77b4'), 
                                    ('_annealed', 'Saha Annealed', '#ff7f0e'),
                                    ('', 'Base Curvature', '#2ca02c')]:
            
            # Identify columns for this metric and suffix
            # Match: .../factor_suffix/m_key OR .../factor/m_key if suffix is empty
            if suffix:
                cols = [c for c in df.columns if suffix in c and c.endswith(f"/{m_key}")]
            else:
                # Legacy check: skip if we already found suffixed versions of this run
                if found_any: continue
                # Match only if the parent directory doesn't have _raw or _annealed
                cols = [c for c in df.columns if "/A/" in c or "/G/" in c]
                cols = [c for c in cols if c.endswith(f"/{m_key}") and "_raw" not in c and "_annealed" not in c]

            if cols:
                found_any = True
                print(f"Found {len(cols)} columns for {m_key}{suffix}")
                if m_key == 'log_det_delta':
                    vals = df[cols].fillna(0).abs().max(axis=1)
                else:
                    vals = df[cols].mean(axis=1).ffill()
                
                axes[i].plot(df['step'] if 'step' in df.columns else df.index, 
                           vals, label=label, color=color, lw=2, alpha=0.8)
        
        axes[i].set_ylabel(ylabel, fontweight='semibold')
        axes[i].set_title(title, fontsize=13, fontweight='bold', pad=10)
        axes[i].grid(True, which='both', linestyle='--', alpha=0.5)
        if found_any:
            axes[i].legend(loc='upper right')
        
        if m_key == 'kappa':
            axes[i].set_yscale('log')

    axes[3].set_xlabel('Training Step')
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    print(f"Done! Saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SABER-KFAC Diagnostic Plot")
    parser.add_argument("run_path", type=str, help="W&B run path")
    parser.add_argument("--out", type=str, default="saber_diagnostics_dual.png", help="Output filename")
    
    args = parser.parse_args()
    plot_saber_diagnostics(args.run_path, args.out)
