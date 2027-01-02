# Renaming the GitHub repository to gpu-bridge

The code no longer uses the old name, but the GitHub repository is still `philip-tsoi-hklttl/colab-blender`. Renaming it
needs the owner's explicit approval.

GitHub keeps history and redirects old clone and web URLs. Colab's GitHub URLs may not follow the redirect.

1. Merge open branches, and finish running jobs.
2. Rename: GitHub → Settings → General → Repository name → `gpu-bridge`. Never create a new repository under the old name:
   that ends the redirects.
3. Update links: `git grep -l "philip-tsoi-hklttl/colab-blender"` lists the files. Change `backends/colab/notebook.py`
   rather than the notebooks, then run `gpu-bridge colab notebooks`.
4. Push the notebooks, then set `GPU_BRIDGE_COLAB_NOTEBOOK_URL` in every `.env` and check with
   `gpu-bridge colab check --live`.
5. In each clone: `git remote set-url origin https://github.com/philip-tsoi-hklttl/gpu-bridge.git`.
