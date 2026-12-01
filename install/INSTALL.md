# Installing VisoPupil from source

This guide describes the installation of VisoPupil from its source code on
macOS and Windows; no prior knowledge of Python is required. The
standalone application, which requires neither Python nor a network
connection, is described in the
[README](../README.md#standalone-application).

The installation takes 5 to 10 minutes and comprises four stages:

1. Download of VisoPupil from GitHub.
2. Installation of Python 3.12, once per computer (Python 3.10, 3.11
   and 3.13 are also supported; 3.14 and later are not).
3. Execution of the installer script included with VisoPupil.
4. Start of the application with the **Launch VisoPupil** launcher.

---

## macOS

### 1. Download

1. https://github.com/michaeldespitiaarias/VisoPupil → **Code** → **Download ZIP**.
2. The unpacked folder (`VisoPupil-main/`, which may be renamed `VisoPupil/`)
   is placed in any location, such as `~/Applications/` or
   `~/Documents/`.

### 2. Python

1. https://www.python.org/downloads/release/python-31210/ → *Files* →
   **macOS 64-bit universal2 installer**.
2. The downloaded `.pkg` is run with its default settings.

### 3. Installer

1. In Finder, `install/install.sh` inside the VisoPupil folder is opened
   with a double click. If it opens as text, the file is dragged onto a
   Terminal window and run with Return.
2. The packages are downloaded in 2 to 5 minutes; the script ends with
   `✓ Installation complete`.

### 4. Start

`app/Launch VisoPupil.command` is opened with a double click. On first use
macOS may report that the file comes from an unidentified developer; it
is then opened from the context menu (**Open** → **Open**), and
subsequent double clicks open it directly.

---

## Windows

### 1. Download

1. https://github.com/michaeldespitiaarias/VisoPupil → **Code** → **Download ZIP**.
2. The archive is unpacked (**Extract All**) to any location, such as
   `Documents\VisoPupil`.

### 2. Python

1. https://www.python.org/downloads/release/python-31210/ → *Files* →
   **Windows installer (64-bit)**.
2. On the first screen of the installer, **Add python.exe to PATH** is
   selected before **Install Now**; without it, the installer script
   cannot find Python.

### 3. Installer

1. `install\install.bat` inside the VisoPupil folder is opened with a
   double click.
2. The packages are downloaded in 2 to 5 minutes; the script ends with
   `Installation complete`, and any key closes the window.

### 4. Start

`app\Launch VisoPupil.bat` is opened with a double click. On first use
Windows SmartScreen may display *Windows protected your PC*; **More
info** → **Run anyway** allows it, and subsequent double clicks open it
directly.

---

## Use

The launchers inside `app/` start the application without a terminal:
`Launch VisoPupil.command` (macOS) and `Launch VisoPupil.bat` (Windows). A
shortcut is created with **Make Alias** (macOS, then moved to the
Desktop or the Dock) or **Send to → Desktop (create shortcut)**
(Windows).

## Updating

The new version is downloaded over the previous folder, and the
installer script is run again to install any new dependency. Data and
output folders are not affected.

## Troubleshooting

| Symptom | Resolution |
|---|---|
| *Python 3.10 to 3.13 not found* | Python 3.12 is installed (stage 2); on Windows, with **Add python.exe to PATH** selected |
| *tkinter is missing* (Linux) | `sudo apt install python3-tk` (Debian, Ubuntu); tkinter is included with Python on macOS and Windows |
| The launcher opens a terminal but no window appears | The installer script is run again; it completes an interrupted installation |
| Errors after an update | The hidden `.venv/` folder inside the VisoPupil folder is deleted and the installer script is run again |
| The Data step reports a contract check | Each check names the file and the recording at fault (a raw file without a manifest row, a frame count that differs, a trial without stimulus time, folders with different protocols); the station folder is corrected and loaded again |
| *Compare-by column not present* in Statistical Analysis | The column selected on the Factors step is absent from `pupil_metrics_report.csv`; Pupil Analysis must have been run for the current project with a metadata table containing that column |

Other problems are reported as an issue at
https://github.com/michaeldespitiaarias/VisoPupil/issues, with the text
shown by the terminal (macOS) or by the installer window (Windows) and
the log file (`~/Library/Logs/VisoPupil/VisoPupil.log` on macOS,
`%LOCALAPPDATA%\VisoPupil\Logs\VisoPupil.log` on Windows).
