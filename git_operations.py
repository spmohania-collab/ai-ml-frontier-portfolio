import subprocess
import os

os.chdir("C:\\Users\\Shakti\\.gemini\\antigravity\\scratch\\ai-ml-frontier-portfolio")

# Add all files
result = subprocess.run(["git", "add", "."], capture_output=True, text=True)
print("git add stdout:", result.stdout)
print("git add stderr:", result.stderr)

# Commit
result = subprocess.run(["git", "commit", "-m", "Add cloud-ready Master Portfolio Hub (hub_app.py)"], capture_output=True, text=True)
print("git commit stdout:", result.stdout)
print("git commit stderr:", result.stderr)

# Push
result = subprocess.run(["git", "push", "origin", "main"], capture_output=True, text=True)
print("git push stdout:", result.stdout)
print("git push stderr:", result.stderr)

print("All git operations completed.")