import subprocess
import sys
import re
from datetime import datetime
from tqdm import tqdm

def train():
    cmd = [
        sys.executable, "src/train.py",
        "--config", "configs/deepspace.yaml"
    ]

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1
    )

    total_epochs = 3
    current_epoch = 0
    pbar = tqdm(total=total_epochs, desc="Training", unit="epoch",
                bar_format="{l_bar}{bar:40}{r_bar}")

    for line in process.stdout:
        line = line.strip()

        epoch_match = re.search(r'^\s*(\d+)/(\d+)\s+', line)
        if epoch_match:
            new_epoch = int(epoch_match.group(1))
            total_epochs = int(epoch_match.group(2))

            if new_epoch > current_epoch:
                pbar.update(new_epoch - current_epoch)
                current_epoch = new_epoch

                # Extract losses if present
                loss_match = re.search(
                    r'([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', line
                )
                if loss_match:
                    pbar.set_postfix({
                        "box": loss_match.group(2),
                        "cls": loss_match.group(3),
                        "dfl": loss_match.group(4)
                    })

        if "Results saved" in line:
            tqdm.write(f"\n  {line}")

        if "ERROR" in line:
            tqdm.write(f"  ERROR: {line}")

    pbar.close()
    process.wait()

    if process.returncode == 0:
        print("\nTraining complete!")
        print("Weights saved under star_cluster_segmentation/<run name>/weights/ (see the log above)")
    else:
        print("\nTraining failed.")

if __name__ == "__main__":
    train()