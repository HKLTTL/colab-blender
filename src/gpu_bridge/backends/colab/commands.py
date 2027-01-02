"""`gpu-bridge colab …`: sign-in, account profiles and the runner notebooks; and the doctor's Colab checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ...context import Check
from ...errors import EXIT_INFRA, EXIT_OK, BridgeError
from ...settings import Settings
from ...storage import Storage
from . import browser
from .config import DEFAULT_PROFILE, ColabConfig, add_profile, list_profiles
from .notebook import write_notebooks


def checks(cfg: ColabConfig, live: bool = False) -> list[Check]:
    missing = cfg.missing()
    rows = [Check("Colab configuration", not missing, f"profile {cfg.profile}" if not missing else
                  "missing " + ", ".join(missing), "See docs/COLAB.md.")]
    if not any("GCS" in m for m in missing):
        try:
            st = Storage(cfg.settings)
            st.self_test()
            rows.append(Check("bucket read/write/sign", True, st.url))
        except Exception as e:
            rows.append(Check("bucket read/write/sign", False, str(e)[:300],
                              "The service account needs roles/storage.objectAdmin on the bucket."))
    rows.append(Check("Chrome profile", cfg.signed_in_once, cfg.chrome_profile_dir, f"Run `{cfg.login_command}`."))
    if live and cfg.signed_in_once and not missing:
        try:
            with browser.ColabSession(cfg, lambda message: None) as cs:
                cs.open_notebook("T4")
                detail = f"notebook runtime {cs.check_accelerator()}"
            rows.append(Check("Colab signed in, notebook loads", True, detail))
        except BridgeError as e:
            rows.append(Check("Colab signed in, notebook loads", False, e.message, e.hint))
    return rows


def cmd_login(a) -> int:
    browser.login(ColabConfig.load(Settings.load(), a.profile))
    return EXIT_OK


def cmd_profile(a) -> int:
    settings = Settings.load()
    if a.action == "add":
        if not a.name:
            raise BridgeError("CONFIG", "Profile name missing", "gpu-bridge colab profile add NAME")
        path = add_profile(settings, a.name)
        print(f"Wrote {path}\nNext: `{ColabConfig.load(settings, a.name).login_command}`", file=sys.stderr)
        return EXIT_OK
    active = settings.get("PROFILE", DEFAULT_PROFILE)
    rows = []
    for name in (DEFAULT_PROFILE, *list_profiles(settings)):
        try:
            c = ColabConfig.load(settings, name)
            rows.append({"profile": name, "active": name == active, "chromeProfileDir": c.chrome_profile_dir,
                         "port": c.chrome_debug_port, "loginDone": c.signed_in_once})
        except BridgeError as e:
            rows.append({"profile": name, "active": name == active, "error": e.message})
    print(json.dumps(rows, indent=2))
    return EXIT_OK


def cmd_notebooks(a) -> int:
    print("\n".join(str(p) for p in write_notebooks(Path(a.out))))
    return EXIT_OK


def cmd_check(a) -> int:
    rows = checks(ColabConfig.load(Settings.load(), a.profile), a.live)
    for c in rows:
        print(f"[{'OK  ' if c.ok else 'FAIL'}] {c.name}: {c.detail}" + (f"\n       -> {c.hint}" if not c.ok else ""))
    return EXIT_OK if all(c.ok for c in rows) else EXIT_INFRA


def add_commands(sub) -> None:
    def sp(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        return s

    for name, fn, help_ in (("login", cmd_login, "open Chrome to sign in to Google, once per profile"),
                            ("check", cmd_check, "check one profile: bucket, Chrome and (--live) sign-in")):
        s = sp(name, fn, help_)
        s.add_argument("--profile", help="account profile; default: GPU_BRIDGE_PROFILE or the plain .env")
        if name == "check":
            s.add_argument("--live", action="store_true", help="also open the notebook in Colab")
    s = sp("profile", cmd_profile, "list account profiles, or add one")
    s.add_argument("action", choices=["list", "add"], nargs="?", default="list")
    s.add_argument("name", nargs="?")
    s = sp("notebooks", cmd_notebooks, "regenerate the runner notebooks, one per GPU type")
    s.add_argument("--out", default="notebooks", help="folder (default: ./notebooks)")
