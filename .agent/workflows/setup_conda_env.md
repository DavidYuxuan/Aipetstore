---
description: Create a new Miniconda environment and install requirements
---

1. Open your terminal (PowerShell or Command Prompt).
2. Create a new Conda environment named `aipetstore` (or any name you prefer) with Python 3.10:
   ```powershell
   conda create -n aipetstore python=3.10 -y
   ```
   // turbo
3. Activate the new environment:
   ```powershell
   conda activate aipetstore
   ```
4. Install the required packages from `requirements.txt`:
   ```powershell
   pip install -r requirements.txt
   ```
   // turbo

> [!NOTE]
> Ensure you are in the root directory of the project where `requirements.txt` is located.
