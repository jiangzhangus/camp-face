# Face-pic

Face-pic finds registered people in activity photos and saves a copy of each matching photo in a folder named for that person. Run it from a terminal using either the standalone executable or the Python source.

## 1. Prepare your photos

Create a working folder like the example below. Open PowerShell on Windows or Terminal on macOS in that folder. Relative paths in the commands below are resolved from there.

```text
face-pic/
  face_registry/
    Connie.jpg
    Henry.jpg
  Field Trip/
    IMG_6209.jpg
    IMG_6210.HEIC
```

- **Reference portraits.** Put one clear, front-facing portrait per person in `face_registry`. The filename supplies the registered name, so `Connie.jpg` registers Connie. The program skips portraits unless it detects exactly one face. At least one person must register successfully.
- **Activity photos.** Put the photos to search in a separate folder such as `Field Trip`. Both portraits and activity photos can be JPG, JPEG, PNG, HEIC, or HEIF. The program scans only files directly inside each input folder. Pass each folder you want to scan as a separate argument.
- **Output.** The program creates `face_matched` automatically. If multiple input folders contain different photos with the same filename, use separate output folders for those runs to avoid overwriting results.

## 2. Run the program

Choose one of the following methods.

### Option A. Use the standalone executable

Download the build for your platform from a completed **Build binaries** workflow run under **Artifacts**. Extract the executable into the working folder alongside `face_registry`. The executable includes its Python dependencies.

| Platform | Archive | Command to scan the example folder |
| --- | --- | --- |
| Windows x64 (PowerShell) | `face-pic-windows-x64.zip` | `.\face-pic.exe "Field Trip"` |
| macOS with Apple silicon | `face-pic-macos-arm64.tar.gz` | `./face-pic "Field Trip"` |
| macOS with Intel | `face-pic-macos-intel.tar.gz` | `./face-pic "Field Trip"` |

If Terminal reports “permission denied” for the extracted macOS executable, run `chmod +x ./face-pic` in the working folder and retry.

### Option B. Run from Python source

Use the project folder containing `main.py` and `requirements.txt` as your working folder. These commands use Python 3.12, the version used by the build workflow. Create the virtual environment and install dependencies once.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --prefer-binary -r requirements.txt
.\.venv\Scripts\python.exe main.py "Field Trip"
```

**macOS Terminal**

```sh
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install --prefer-binary -r requirements.txt
./.venv/bin/python main.py "Field Trip"
```

For later runs, repeat just the last command with your activity folder names. If installation fails while compiling `dlib`, check the build error for a missing CMake or C++ compiler. The standalone executable is also available for running without a local build.

### Multiple folders and custom settings

The executable and Python script accept the same arguments. This PowerShell example scans two folders, loads portraits from `Portraits`, and writes results to `Trip Results`. Quote paths containing spaces.

```powershell
.\face-pic.exe "Field Trip" "Sports Day" --registry-dir "Portraits" --output-dir "Trip Results" --match-tolerance 0.35
```

| Argument | Purpose | Default |
| --- | --- | --- |
| `DIR [DIR ...]` | One or more activity folders to scan. | Required |
| `--registry-dir PATH` | Folder containing the named reference portraits. | `face_registry` |
| `--output-dir PATH` | Folder where the program writes results. | `face_matched` |
| `--match-tolerance NUMBER` | Maximum face distance for a match. Lower values make matching stricter. | `0.4` |
| `-h`, `--help` | Print command-line help and exit. | |

## 3. Find and interpret the results

Wait for **PROCESSING COMPLETE!** in the terminal. The summary counts activity images with a match, images with no match, processing failures, and folders skipped due to errors. A photo with several registered people counts as one matched image and appears in each matched person's folder.

```text
face_matched/
  Connie/
    Connie_IMG_6209.jpg       # Matched photo
    Connie_IMG_6209_.jpg      # Same photo with face boxes and labels
  _unknown/
    IMG_6211.jpg              # No registered person matched
```

Output copies are resized to half the input width and height. HEIC and HEIF photos are written as JPEGs with `.jpg` appended to the source filename, for example `Connie/Connie_IMG_6210.HEIC.jpg` or `_unknown/IMG_6210.HEIC.jpg`. The trailing underscore on an annotated copy goes immediately before the final extension.

**Debug mode is on by default.** It uses one worker, prints detailed logs, and saves no-match photos under `_unknown`. A photo counts as a no-match when no face is detected or no detected face matches a registered portrait. To use multiple workers and skip saving no-match photos, set `DEBUG_MODE=0` before running. Matched photos and their annotated copies are saved in both modes.

| Shell | Example |
| --- | --- |
| Windows PowerShell | Set `$env:DEBUG_MODE = "0"`, then run your usual command. Set it to `"1"` to restore debug mode in that session. |
| macOS Terminal | Run `DEBUG_MODE=0 ./face-pic "Field Trip"` for a single run. |

## Build a standalone executable

To build locally, first complete the Python setup above. From the project folder, run the command for your platform. The executable appears in `dist/`.

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m PyInstaller --onefile --name face-pic --collect-data face_recognition_models main.py
```

```sh
# macOS Terminal
./.venv/bin/python -m PyInstaller --onefile --name face-pic --collect-data face_recognition_models main.py
```

To build all three platform archives, push the application and `.github/workflows/build-binaries.yml` to GitHub with the workflow on the default branch. Open **Actions → Build binaries → Run workflow**, select the branch, and start the run. Each build tests the executable with `--help` before uploading its archive.
