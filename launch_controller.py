"""Open a window immediately, then load the model behind it.

PyInstaller uses this as the entry point so the first thing a person sees is
the loading message, not a blank wait while PyTorch imports.
"""

from __future__ import annotations

import tkinter as tk


def main() -> None:
    splash = tk.Tk()
    splash.title("Room controller")
    splash.geometry("460x140")
    splash.configure(bg="#f4f1ea")
    tk.Label(
        splash,
        text="Loading the occupancy model…",
        bg="#f4f1ea",
        fg="#1c1915",
        font=("Segoe UI", 14),
    ).pack(expand=True)
    splash.update()

    from controller_app import ControllerApp, load_rooms

    config, slices, controllers = load_rooms()
    splash.destroy()
    if not slices:
        raise SystemExit("The test split has no rooms.")
    ControllerApp(config, slices, controllers).run()


if __name__ == "__main__":
    main()
