# CrisisOS Development & Deployment Workflow

This document outlines the professional workflow for maintaining and deploying the CrisisOS system.

## 1. Local Development Cycle

1. **Environment**: Ensure your `.env` file contains your `OPENAI_API_KEY`.
2. **Edit**: Modify `environment.py`, `models.py`, or `demo_ui.py`.
3. **Test**: Run `python demo_ui.py` (or `python app.py`) to verify changes locally.
4. **Commit**:
   ```bash
   git add .
   git commit -m "Brief description of changes"
   ```

## 2. GitHub Deployment (Version Control)

To push your code to GitHub:

1. Create a new repository on [GitHub](https://github.com/new).
2. Connect your local repo (first time only):
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/CrisisOS.git
   git branch -M main
   git push -u origin main
   ```
3. Future updates:
   ```bash
   git push
   ```

## 3. Hugging Face Deployment (Live Demo)

To host your dashboard on Hugging Face Spaces:

1. Create a new **Gradio** Space on [Hugging Face](https://huggingface.co/new-space).
2. **Secrets Configuration**:
   - Go to **Settings** > **Variables and secrets**.
   - Add a new **Secret** named `OPENAI_API_KEY` and paste your key.
3. **Connect**:
   - If you want to use HF's Git:
     ```bash
     git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/CrisisOS
     git push hf main
     ```
   - *Alternatively*: Connect your GitHub repository to the Space in the HF Space settings for automatic deployment.

## 4. Best Practices

- **Never Commit Secrets**: The `.gitignore` prevents `.env` from being pushed. Always use Environment Variables or HF Secrets.
- **Requirements**: If you install a new package, add it to `requirements.txt`.
- **Large Files**: Avoid committing large datasets or models directly to Git. Use Hugging Face LFS if necessary.
