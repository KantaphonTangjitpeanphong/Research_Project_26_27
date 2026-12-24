# CNN_Experiment: CPU vs GPU training

LeNet-5 (small) and AlexNet (large), each trained on CPU and GPU.
50 trials x 100 epochs per setup, on 128x128 greyscale brain MRI images.

| File | What it is |
|---|---|
| `prepare_dataset.py` | Downloads and prepares the images. Original, unchanged (crop threshold 30). |
| `train_mac.py` | The Mac training script. Original copy from 3 November 2026. |
| `train_windows.py` | The PC training script. Rebuilt on 24 December 2026 from `train_mac.py`. |
| `filter_power_temp.py` | Keeps only the power and temperature columns of a HWiNFO log. Original. |

If you still have the `train_windows.py` that the PC used before it was formatted,
compare the two before adding new trials to old PC results.

## Set up the PC (once)

Install Python 3.13 from python.org (not the Microsoft Store), VS Code with the
Python and Claude Code extensions, and HWiNFO64. Then, in PowerShell:

```powershell
cd $HOME\Documents\CNN_Experiment
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python prepare_dataset.py
```

- The check should print `2.14.1+cu130 True`.
- If PowerShell says running scripts is disabled, run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
- The PIXEL FINGERPRINT must match the Mac's:
  `b2ce6b9c725512f0d3a38c44e1ab0c3ecdb56fe91660a25bca63f83abbedd6a6`

## Before each run

1. Set sleep to Never, pause Windows Update and close other programs.
2. In HWiNFO64 (Sensors-only, 1000 ms polling), log 5 minutes of idle power.
3. Start a second log for the training run.

## Train

```powershell
.venv\Scripts\Activate.ps1
python train_windows.py --model large --device gpu
```

Use `--model small` or `large`, and `--device cpu` or `gpu`. Run one setup at a time.

- Type `go` to start, and again after every 10 trials.
- Add `--no-breaks` to skip those pauses. They are still recorded in `sessions.csv`.
- Add `--dry-run` for a quick test that is kept apart from the real results.
- To resume after stopping, run the same command again.

## Keep after each run

Both HWiNFO logs and the whole `results\WINDOWS_...` folder. `trials.csv` holds the
start and end times needed to match the power log to each trial.
