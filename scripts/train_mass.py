# train_mass.py: like train.py, but the model learns pancreas and mass as two separate things.
# Experiment 6. The final outline is still pancreas + mass together, so the score is comparable.
# Run: python scripts/train_mass.py NAME      (example: unet_mass, the fixed version)
#      python scripts/train_mass.py NAME v1   (the first try, where the model stopped finding masses)
# Needs: data/slices/train3m.npz and val3m.npz from make_slices_mass.py
# Saves: models/NAME.pt and outputs/train_log_NAME.csv

import os
import sys
import time
import numpy as np
import torch
from unet import UNet

NAME = sys.argv[1]    # The model's name.
VERSION = sys.argv[2] if len(sys.argv) > 2 else "v2"    # v2 unless you type v1.

EPOCHS = 5     # Same as the other models.
BATCH = 16

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Training on:", device, flush=True)

# Load the 3-slice examples whose masks keep the mass apart (0 nothing, 1 pancreas, 2 mass).
train = np.load("data/slices/train3m.npz")
val = np.load("data/slices/val3m.npz")
train_x, train_y = torch.from_numpy(train["images"]), torch.from_numpy(train["masks"])
val_x, val_y = torch.from_numpy(val["images"]), torch.from_numpy(val["masks"])
print("Train slices:", len(train_x), " Val slices:", len(val_x), flush=True)

# Get slices ready. The answer is now a class number per pixel, not a yes or no.
def to_model(images, masks):
    x = images.float().div(255).to(device)
    y = masks.long().to(device)
    return x, y

# The loss has two checks, like before, but now for each class.
# Check 1: is each pixel given the right class?
# In v1 the model learned to stop calling anything mass, because mass pixels are rare.
# v2 makes a mass pixel count 6 times more, because the training set has 6.1 times more pancreas pixels than mass pixels.
if VERSION == "v1":
    class_loss = torch.nn.CrossEntropyLoss()
else:
    class_loss = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 6.0]).to(device))

def loss_fn(guess, truth):
    sure = torch.softmax(guess, dim=1)    # For each pixel: how sure for nothing, pancreas, and mass.
    dice_sum = 0
    for c in [1, 2]:                      # Check 2: the overlap for pancreas and for mass.
        target = (truth == c).float()
        overlap = (sure[:, c] * target).sum()
        dice_sum += (2 * overlap + 1) / (sure[:, c].sum() + target.sum() + 1)
    return class_loss(guess, truth) + (1 - dice_sum / 2)

torch.manual_seed(0)    # Same start as the other models.
model = UNet(width=16, slices=3, classes=3).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
print("Model:", NAME, " version:", VERSION, " weights:", sum(p.numel() for p in model.parameters()), flush=True)

os.makedirs("models", exist_ok=True)
log = open("outputs/train_log_" + NAME + ".csv", "w")
log.write("epoch,train_loss,val_dice,val_mass_dice,minutes\n")
best_dice = 0

for epoch in range(1, EPOCHS + 1):
    start = time.time()

    # Learning time: the same 4 steps as always.
    model.train()
    order = torch.randperm(len(train_x))
    batches = len(order) // BATCH
    loss_sum = 0
    for n in range(batches):
        pick = order[n * BATCH:(n + 1) * BATCH]
        x, y = to_model(train_x[pick], train_y[pick])

        guess = model(x)             # 1. The model makes a guess.
        loss = loss_fn(guess, y)     # 2. Measure how wrong it is.
        optimizer.zero_grad()
        loss.backward()              # 3. Work out which way each weight should move.
        optimizer.step()             # 4. Move every weight a small step.

        loss_sum += loss.item()
        if n % 100 == 0:
            print("  epoch", epoch, " batch", n, "of", batches, " loss", round(loss.item(), 3), flush=True)

    # Exam time. The outline is every pixel called pancreas or mass, same as the other models.
    model.eval()
    overlap = guessed = true = 0
    m_overlap = m_guessed = m_true = 0
    with torch.no_grad():
        for i in range(0, len(val_x), BATCH):
            x, y = to_model(val_x[i:i + BATCH], val_y[i:i + BATCH])
            label = model(x).argmax(dim=1)    # The class the model is most sure about.
            outline, truth = (label > 0).float(), (y > 0).float()
            overlap += (outline * truth).sum().item()
            guessed += outline.sum().item()
            true += truth.sum().item()
            m_out, m_truth = (label == 2).float(), (y == 2).float()    # Also score the mass alone.
            m_overlap += (m_out * m_truth).sum().item()
            m_guessed += m_out.sum().item()
            m_true += m_truth.sum().item()
    val_dice = 2 * overlap / (guessed + true)
    mass_dice = 2 * m_overlap / (m_guessed + m_true)

    minutes = (time.time() - start) / 60
    train_loss = loss_sum / batches
    print("EPOCH", epoch, " train loss", round(train_loss, 3), " val Dice", round(val_dice, 3), " mass Dice", round(mass_dice, 3), " minutes", round(minutes, 1), flush=True)
    log.write(str(epoch) + "," + str(round(train_loss, 4)) + "," + str(round(val_dice, 4)) + "," + str(round(mass_dice, 4)) + "," + str(round(minutes, 1)) + "\n")
    log.flush()

    # Keep the model with the best outline score, the same rule as the other models.
    if val_dice > best_dice:
        best_dice = val_dice
        torch.save(model.state_dict(), "models/" + NAME + ".pt")
        print("  saved new best model", flush=True)

log.close()
print("Finished. Best val Dice:", round(best_dice, 3))
