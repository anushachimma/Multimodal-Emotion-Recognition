# Fix Git Push (408 Timeout – repo too large)

Your push failed because the repo is **~685 MB** (likely the TESS dataset + model checkpoints). GitHub times out on large pushes.

## Step 1: Stop tracking large files (keep them on disk)

Run these in **PowerShell** from the project folder:

```powershell
cd C:\Users\a9966\OneDrive\Desktop\project

# Stop tracking dataset (files stay on your PC)
git rm -r --cached data/tess 2>$null; git rm -r --cached "data/TESS Toronto emotional speech set data" 2>$null

# Stop tracking model checkpoints
git rm -r --cached models/speech_pipeline/checkpoints 2>$null
git rm -r --cached models/text_pipeline/checkpoints 2>$null
git rm -r --cached models/fusion_pipeline/checkpoints 2>$null

# Stop tracking Python cache
git rm -r --cached models/speech_pipeline/__pycache__ 2>$null
git rm -r --cached models/text_pipeline/__pycache__ 2>$null
git rm -r --cached models/fusion_pipeline/__pycache__ 2>$null
git rm -r --cached data/__pycache__ 2>$null
```

## Step 2: Commit and push

```powershell
git add .gitignore
git add -A
git status
git commit -m "Add .gitignore and remove large files from tracking"
git push -u origin main
```

If **push still fails** (because old commits still contain the big files), use Step 3.

---

## Step 3: If push still times out – fresh history

Your history is still large. Push only the current code (no big files in history):

```powershell
cd C:\Users\a9966\OneDrive\Desktop\project

# Create a new branch with no history
git checkout --orphan temp_branch
git add -A
git commit -m "Initial commit - code and results only"

# Replace main with this
git branch -D main
git branch -m main

# Push (overwrites remote main)
git push -u origin main --force
```

After this, your repo will be small. **Dataset and checkpoints stay only on your PC** (they are in `.gitignore`). In the README you can add: “Download TESS from Kaggle and place in `data/tess/`.”
