"""
saber-optim: SABER-KFAC second-order optimizer.

The main class is SaberKFAC. Because the implementation file is named
saber-kfac.py (hyphen makes it non-importable via a normal import statement),
use the loader from the parent package:

    from saber_optim_loader import load_saber_kfac
    SaberKFAC = load_saber_kfac()

Sibling modules (layers, operators, utils) are imported normally by
saber-kfac.py at load time.
"""
