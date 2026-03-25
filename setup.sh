git clone https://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@github.com/Anish-1101-lab/SABER-KFAC
cd SABER-KFAC
git checkout refactor/experiments

pip install uv
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt 