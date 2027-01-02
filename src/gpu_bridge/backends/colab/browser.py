"""Drives consumer Colab through *your own* Chrome profile (Playwright over CDP).

Why your own Chrome: Google blocks sign-in from automation-launched browsers, and consumer
Colab has no API. So `gpu-bridge colab login` opens a normal Chrome window on a dedicated profile where
you sign in once. Later runs start that profile with a local debugging port and attach to it.

Selectors rely on Colab's stable `command` attributes and its notebook model where they can,
not on visible English text. Dialog handling falls back to English text, so Chrome is started
with --lang=en-US.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from ...errors import BridgeError
from .config import ColabConfig

FIND_PARAM_CELL = """(marker) => {
  const m = window.colab && colab.global && colab.global.notebookModel;
  if (!m) return null;
  const cells = m.getCells();
  for (let i = 0; i < cells.length; i++) {
    if (cells[i].getText().includes(marker)) return i;
  }
  return -1;
}"""

SET_CELL_TEXT = """([idx, text]) => {
  const cell = colab.global.notebookModel.getCells()[idx];
  cell.setText(text);
  return cell.getText() === text;
}"""

ACCELERATOR = """() => {
  const m = colab.global.notebookModel;
  const r = {};
  try { r.accelerator = m.getAccelerator(); } catch (e) {}
  try { r.model = m.getAcceleratorModel(); } catch (e) {}
  return r;
}"""

SIGNED_OUT = """() => {
  const links = [...document.querySelectorAll('a[href*="accounts.google.com"], a[href*="ServiceLogin"]')];
  return links.some(a => a.offsetParent !== null);
}"""

DIALOGS = """() => {
  const sel = 'mwc-dialog[open], md-dialog[open], paper-dialog[opened], colab-dialog, [role=dialog], [role=alertdialog]';
  const out = [];
  for (const d of document.querySelectorAll(sel)) {
    if (!d.offsetParent && getComputedStyle(d).position !== 'fixed') continue;
    const text = (d.innerText || d.textContent || '').trim().replace(/\\s+/g, ' ');
    if (!text) continue;
    const buttons = [...d.querySelectorAll('button, mwc-button, md-text-button, md-filled-button, paper-button')]
      .map(b => (b.innerText || b.textContent || b.getAttribute('label') || '').trim()).filter(Boolean);
    out.push({text: text.slice(0, 600), buttons});
  }
  return out;
}"""


def cdp_url(cfg: ColabConfig) -> str:
    return f"http://127.0.0.1:{cfg.chrome_debug_port}"


def cdp_alive(cfg: ColabConfig) -> bool:
    try:
        with urllib.request.urlopen(cdp_url(cfg) + "/json/version", timeout=2) as r:
            return "webSocketDebuggerUrl" in json.loads(r.read())
    except Exception:
        return False


def _profile_in_use(cfg: ColabConfig) -> bool:
    prof = Path(cfg.chrome_profile_dir)
    return any((prof / n).exists() for n in ("lockfile", "SingletonLock"))


def _spawn(args: list[str]) -> subprocess.Popen:
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)


def login(cfg: ColabConfig) -> None:
    """Open a plain Chrome window (no debugging port) on the dedicated profile so the user can sign in."""
    if not cfg.chrome_path:
        raise BridgeError("CONFIG", "Chrome/Edge not found", "Set GPU_BRIDGE_CHROME_PATH in .env")
    Path(cfg.chrome_profile_dir).mkdir(parents=True, exist_ok=True)
    args = [cfg.chrome_path, f"--user-data-dir={cfg.chrome_profile_dir}", "--no-first-run",
            "--no-default-browser-check", "--lang=en-US",
            "https://accounts.google.com/ServiceLogin?continue=https://colab.research.google.com/",
            cfg.notebook or "https://colab.research.google.com/"]
    proc = subprocess.Popen(args)
    print(f"A Chrome window opened for GPU Bridge profile '{cfg.profile}'.\n"
          "  1. Sign in to the Google account this profile should use.\n"
          "  2. In the Colab tab, if the notebook is in a private GitHub repo, authorise GitHub when asked.\n"
          "  3. Close that Chrome window when done.\n"
          "Waiting for the window to close…")
    proc.wait()
    # Chrome on Windows may hand off to a background process; wait for the profile lock to go.
    for _ in range(30):
        if not _profile_in_use(cfg):
            break
        time.sleep(1)
    print(f"Done. Check with: {cfg.command('colab check --live')}")


def ensure_chrome(cfg: ColabConfig) -> None:
    if cdp_alive(cfg):
        if not _profile_in_use(cfg):  # another browser owns this port: attaching would use the wrong account
            raise BridgeError("BROWSER", f"Port {cfg.chrome_debug_port} belongs to a browser other than profile "
                          f"'{cfg.profile}'", "Close that browser, or give this profile its own GPU_BRIDGE_CHROME_DEBUG_PORT.")
        return
    if _profile_in_use(cfg):
        raise BridgeError("BROWSER", "GPU Bridge's Chrome profile is open without automation enabled",
                      "Close the Chrome window opened by `gpu-bridge colab login`, then retry.")
    if not cfg.chrome_path:
        raise BridgeError("CONFIG", "Chrome/Edge not found", "Set GPU_BRIDGE_CHROME_PATH in .env")
    if not Path(cfg.chrome_profile_dir).exists():
        raise BridgeError("NOT_SIGNED_IN", "No Chrome profile yet", f"Run `{cfg.login_command}` once and sign in to Google.")
    args = [cfg.chrome_path, f"--user-data-dir={cfg.chrome_profile_dir}",
            f"--remote-debugging-port={cfg.chrome_debug_port}", "--remote-allow-origins=*",
            "--no-first-run", "--no-default-browser-check", "--lang=en-US",
            "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows"]
    if cfg.chrome_headless:
        args.append("--headless=new")
    _spawn(args + ["about:blank"])
    for _ in range(40):
        if cdp_alive(cfg):
            return
        time.sleep(0.5)
    raise BridgeError("BROWSER", "Chrome started but its debugging port did not come up",
                  f"Is port {cfg.chrome_debug_port} free? Change GPU_BRIDGE_CHROME_DEBUG_PORT in .env.")


class ColabSession:
    """One Colab tab running one job."""

    def __init__(self, cfg: ColabConfig, log):
        self.cfg, self.log = cfg, log
        self._pw = self.browser = self.page = None
        self._seen_dialogs: set[str] = set()
        self.gpu = "T4"

    def __enter__(self):
        from playwright.sync_api import sync_playwright

        ensure_chrome(self.cfg)
        self._pw = sync_playwright().start()
        self.browser = self._pw.chromium.connect_over_cdp(cdp_url(self.cfg))
        ctx = self.browser.contexts[0] if self.browser.contexts else self.browser.new_context()
        self.page = ctx.new_page()
        return self

    def __exit__(self, *exc):
        try:
            if self.page and not self.page.is_closed():
                self.page.close()
        finally:
            if self._pw:
                self._pw.stop()  # disconnects; Chrome keeps running for the next job

    # ------------------------------------------------------------------ steps
    def open_notebook(self, gpu: str = "T4") -> None:
        self.gpu = gpu
        url = self.cfg.notebook_url(gpu)
        self.log(f"Opening {url}")
        self.page.goto(url, wait_until="domcontentloaded", timeout=120_000)
        try:
            self.page.wait_for_function(
                "() => window.colab && colab.global && colab.global.notebookModel"
                " && colab.global.notebookModel.getCells().length > 0", timeout=120_000)
        except Exception as e:
            raise BridgeError("COLAB_UI", "Colab notebook did not load",
                          f"Check that {url} exists (GPU-specific notebooks must be pushed to GitHub). For a "
                          f"private repo, authorise GitHub in `{self.cfg.login_command}`.") from e
        self.page.wait_for_timeout(2500)
        if self.page.evaluate(SIGNED_OUT):
            raise BridgeError("NOT_SIGNED_IN", "Colab is not signed in in GPU Bridge's Chrome profile",
                          f"Run `{self.cfg.login_command}` and sign in to Google.")

    def inject_manifest(self, cell_text: str, marker: str) -> None:
        idx = self.page.evaluate(FIND_PARAM_CELL, marker.split("=")[0].strip() + " =")
        if idx is None or idx < 0:
            raise BridgeError("COLAB_UI", "MANIFEST_URL cell not found in the notebook",
                          "GPU_BRIDGE_COLAB_NOTEBOOK_URL must point to notebooks/runner.ipynb (rebuild with `gpu-bridge colab notebooks`).")
        try:
            ok = self.page.evaluate(SET_CELL_TEXT, [idx, cell_text])
        except Exception:
            ok = False
        if not ok:  # fallback: type into the editor
            self.log("Notebook model API unavailable; typing into the cell editor instead")
            editor = self.page.locator(".cell.code").nth(idx - 1 if idx > 0 else 0).locator(".monaco-editor")
            editor.click()
            self.page.keyboard.press("Control+A")
            self.page.keyboard.press("Delete")
            self.page.keyboard.insert_text(cell_text)
        self.log("Injected job manifest into the notebook")

    def check_accelerator(self) -> dict:
        acc = self.page.evaluate(ACCELERATOR)
        self.log(f"Notebook runtime: {acc}")
        return acc

    def run_all(self) -> None:
        try:
            self.page.click("#runtime-menu-button", timeout=10_000)
            self.page.click('[command="runall"]', timeout=10_000)
        except Exception:
            self.page.keyboard.press("Control+F9")
        self.log("Triggered Runtime → Run all")

    def handle_dialogs(self, allow_cpu: bool) -> None:
        """Answer the dialogs Colab shows on the way. Raises BridgeError on fatal ones."""
        if self.page.is_closed():
            raise BridgeError("BROWSER", "The Colab tab was closed")
        try:
            dialogs = self.page.evaluate(DIALOGS)
        except Exception:
            return
        for d in dialogs:
            text = d["text"].lower()
            key = text[:120]
            if key not in self._seen_dialogs:
                self._seen_dialogs.add(key)
                self.log(f"Colab dialog: {d['text'][:200]} | buttons={d['buttons']}")
            if "not authored by google" in text or "warning: this notebook" in text:
                self._click(["Run anyway"])
            elif "gpu backend" in text or "cannot connect to gpu" in text or "no gpu" in text:
                if allow_cpu:
                    self._click(["Connect without GPU"])
                else:
                    self._click(["Close", "Cancel"])
                    raise BridgeError("NO_GPU", f"Colab could not assign a GPU (requested {self.gpu})",
                                  "Retry later, or choose another runtime.gpu. GPUs other than T4 "
                                  "need a paid plan with compute units.")
            elif "usage limit" in text:
                raise BridgeError("USAGE_LIMIT", "Colab usage limits reached on this account",
                              "Wait for the quota to reset, or add compute units to this account. Colab prohibits "
                              "switching accounts to get around limits.")
            elif "robot" in text or "captcha" in text:
                raise BridgeError("CAPTCHA", "Colab is asking for a human check",
                              "Complete it in the Chrome window, then retry.")
            elif "still there" in text or "are you still" in text:
                self._click(["I'm here", "Yes", "Connect", "OK"])
            elif "runtime disconnected" in text or "unable to connect to the runtime" in text:
                raise BridgeError("RUNTIME_LOST", "The Colab runtime disconnected", "Retry the job.")

    def _click(self, labels: list[str]) -> bool:
        for label in labels:
            for role_sel in (f'button:has-text("{label}")', f'mwc-button:has-text("{label}")',
                             f'md-text-button:has-text("{label}")', f'md-filled-button:has-text("{label}")',
                             f'paper-button:has-text("{label}")'):
                loc = self.page.locator(role_sel).filter(visible=True)
                if loc.count():
                    loc.first.click()
                    self.log(f"Clicked '{label}'")
                    self.page.wait_for_timeout(1000)
                    return True
        return False

    def screenshot(self, path: str) -> None:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.page.screenshot(path=path, full_page=False)
        except Exception:
            pass
