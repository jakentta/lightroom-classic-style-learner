# Lightroom Style Learner

Learns how **you** edit RAW photos in Lightroom Classic, from the photos you have already
edited, and gives new photos the same kind of edit. You start it from a menu inside
Lightroom. Everything runs on your own PC.

For each photo you select, it does this:

1. sets your usual camera profile and lens corrections, and straightens the photo if it is
   clearly crooked
2. presses Lightroom's own **Auto**
3. adds the changes you usually make after Auto, for example Highlights +5
4. runs Lightroom's AI Denoise on noisy photos, if you switched that on

Every step is in the photo's History panel, so you can undo it.

This is a hobby project, made for one person's photos and shared as it is. It is not made
or supported by Adobe. **Make a backup of your catalogue first.**

## Is it for you?

It needs:

- Windows 11 (Windows 10 is not tested)
- Lightroom Classic **in English**, because the tool reads the names of the steps in your
  edit history. It was made with version 16.
- many photos that you edited yourself, from many different shoots. It has only been tried
  with one large collection, so it is not known how few are enough.
- the habit of starting with the **Auto** button. The tool learns what you change after
  Auto, and stops if it finds fewer than 20 photos edited that way.
- free disk space: about 3 MB for each photo you have edited, and at least 20 GB

It knows the exact colour numbers of the Nikon Z6, Z6 II and D7200, the Olympus E-M1 Mark II
and E-P2, and the DJI Mini 4 Pro. Other cameras get less exact numbers, and that is not
tested. A photo from a camera that is not in what it learned is left alone.

Do not expect magic. It copies habits, not taste. White balance stays As Shot, and it does
not crop, use masks or remove spots.

## What it never does

- It never sends photos, previews or catalogue data to the internet.
- It never changes your catalogue file. It reads a copy, made while Lightroom is closed.
  Only the plugin changes photos, through Lightroom itself, and only those you selected.
- It never changes, moves or renames RAW files.
- It never overwrites an XMP file (the small settings file next to a photo).

## Installing

The commands are for PowerShell, the blue or black command window of Windows. Run them one
at a time.

1. Download this project (green **Code** button > Download ZIP) and unpack it. Move the
   folder that holds this README to a place where it can stay, not inside Dropbox or
   OneDrive. These steps call it `C:\lightroom-style-learner`. If yours has another name,
   change it in the commands.

2. Install Python 3.13:

   ```powershell
   winget install --id Python.Python.3.13 --exact
   ```

3. Install ExifTool, which reads the camera information in photos:

   ```powershell
   winget install --id OliverBetz.ExifTool --exact
   ```

4. Open a new PowerShell window and go to the folder:

   ```powershell
   cd C:\lightroom-style-learner
   ```

5. Make a Python folder that belongs to this project only:

   ```powershell
   py -3.13 -m venv .venv
   ```

6. Install the Python packages (about 100 MB):

   ```powershell
   & ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
   ```

7. Copy the example settings:

   ```powershell
   Copy-Item config.example.toml config.toml
   ```

8. Write your own folders into `config.toml`:

   ```powershell
   notepad config.toml
   ```

   `catalogue` is your Lightroom catalogue, the file that ends in `.lrcat`. `archive` is
   where the collected data goes. It can be on any drive.

9. Check that everything is in place. This only looks and changes nothing:

   ```powershell
   .\check-setup.cmd
   ```

## Learning for the first time

Close Lightroom. Then:

```powershell
& ".\.venv\Scripts\python.exe" -m style_learner.update
```

It copies the catalogue, collects your edits, measures the photos and learns. **The first
time takes hours** if you have many photos. You can open Lightroom again when it says so.
You can stop it with Ctrl+C; the same command goes on where it stopped.

At the end it makes `reports\learning.html`. This page compares the tool's guesses with your
real edits, on whole shoots that it did not learn from. Look at it before you trust the tool.

## Using the plugin

Add it once: in Lightroom, File > Plug-in Manager > Add, and choose the folder
`lightroom-plugin\StyleLearner.lrplugin` inside the project folder.

1. Import new photos as usual.
2. Select photos that you have **not** edited yet. The plugin replaces their settings. Try
   it with a few photos first.
3. Library > Plug-in Extras > **Apply my style to selected photos**.

**Apply my style, straighten by the camera's level** is for a shoot where every photo should
be level. It uses the level that some cameras store in each photo. Photos without it get the
tool's own straightening.

If Denoise is switched on, Lightroom opens Develop and runs it photo by photo. Do not click
anything until the final message.

The final message says how many photos worked out. If something did not work for a photo, the
message says so and those photos are selected, ready for another try.

You can use the plugin on the same photo again. A photo that gets a turn loses the crop it had.
Otherwise a crop or a turn that you made by hand stays; only the camera's level also undoes a
turn made by hand.

## Keeping the style up to date

The style does not change by itself. Now and then, choose Library > Plug-in Extras > **Learn
from my newest edits**. The same button is in the Plug-in Manager. Lightroom closes, and a
black window does the work and says when you can open Lightroom again. It only does what is
new, so this is much quicker than the first time.

The slider changes come from your newest 16 shoots, so the style follows your taste of today.
Once the plugin has styled a few shoots, only those count, with what you changed afterwards. If
you raise a slider more often than you lower it, the plugin starts a bit higher the next time. It
goes in small steps, so it can take a few rounds of learning to get all the way.

## Getting a newer version

Close Lightroom. Download the project again and copy its files over the old ones. Your
`config.toml`, the Python folder and everything the tool learned stay. Then do step 6 of
Installing again, in case a package has changed.

## Your own rules

In `config.toml` you can choose the cameras to learn from, Denoise and Sharpening Masking
from a certain ISO, and a wish for more or less Vibrance. The file explains each one.

## Without the plugin

The tool can also write an XMP file next to each new RAW photo **before** you import it. To
only see what it would do:

```powershell
& ".\.venv\Scripts\python.exe" -m style_learner.apply "D:\Photos\New shoot" --look
```

Without `--look` it writes the files. Then import the photos with **Add**. The changes after
Auto cannot be written this way, except Vibrance.

## If something goes wrong

- **"A .lock file exists"**: Lightroom was not closed properly. Open it, close it, try again.
- **The plugin says that the tool gave no answer**: the project folder was moved, or the
  Python folder `.venv` is missing. Details are in `reports\plugin-tool-log.txt`.
- **"There are too few photos to learn from"**: edit more photos first.

## Removing it

Remove the plugin in the Plug-in Manager. Then delete the project folder and the `archive`
folder from `config.toml`. Your photos and your catalogue are not in them.

## For programmers

The tests:

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s . -t .
```

The plugin is tested outside Lightroom, with stand-ins for Lightroom's functions
(`tests/plugin_run.lua`). This needs a program with Lua 5.1, for example the one in DaVinci
Resolve, and is skipped without it.

`.gitignore` blocks everything except named kinds of files, so that private photo details
cannot be uploaded by accident, and a test checks this. The code is in `style_learner`; each
file starts with what it does. `measures/cameras.py` holds the numbers for each camera.

## Licence

MIT, see [LICENSE](LICENSE). You may use, change and share this. There is no guarantee.
