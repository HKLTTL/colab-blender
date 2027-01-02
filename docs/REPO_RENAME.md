# Renaming the repository to gpu-bridge

Not done yet: it needs the owner's explicit approval. The specification names `HKLTTL/colab-blender`, but the
remote and all links are currently `philip-tsoi-hklttl/colab-blender`, so **decide the owner first**.

GitHub keeps history and redirects old clone and web URLs. Colab's GitHub URLs may not follow the redirect.

1. Merge open branches, and finish running jobs.
2. Rename: GitHub → Settings → General → Repository name → `gpu-bridge` (and transfer the owner if wanted). Never
   create a new repository under the old name: that ends the redirects.
3. Update links: `git grep -l "philip-tsoi-hklttl/colab-blender"` lists the files. Change `notebook.py` rather than the
   notebooks, then run `cb notebook`.
4. Push the notebooks, then set `COLAB_NOTEBOOK_URL` in every `.env` and check with `cb doctor --colab`.
5. In each clone: `git remote set-url origin https://github.com/OWNER/gpu-bridge.git`. Renaming the local folder
   breaks its `.venv`, and absolute paths in MCP configurations; recreate the venv if you do.
6. Claude Code stores project memory by folder path, so it starts empty after a folder rename.

Keep for compatibility: the `colab_blender` package, the `cb`, `colab-blender` and `colab-blender-mcp` commands, the MCP
server name, `COLAB_BLENDER_*` variables, `.colab-blender/` directories and the GCS prefix. The distribution name in
`pyproject.toml` can become `gpu-bridge` in the same change; uninstall `colab-blender` before reinstalling.
