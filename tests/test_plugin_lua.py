"""Runs the plugin's own Lua files outside Lightroom (see plugin_run.lua).

Only if there is a program with Lua 5.1 on the PC, the version that Lightroom has inside.
DaVinci Resolve brings one. Without it these tests are skipped.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("plugin_run.lua")
PLUGIN = SCRIPT.parent.parent / "lightroom-plugin" / "StyleLearner.lrplugin"
NEEDS = "needs a program with Lua 5.1, for example DaVinci Resolve"


def engine() -> list[str] | None:
    for name in ("lua5.1", "luajit"):
        if shutil.which(name):
            return [name]
    resolve = Path(os.environ.get("ProgramFiles", r"C:\Program Files"),
                   "Blackmagic Design", "DaVinci Resolve", "fuscript.exe")
    return [str(resolve), "-l", "lua"] if resolve.is_file() else None


def run_lua(*more: Path) -> list[str]:
    """What plugin_run.lua writes: a line per case, and more for a real answer of the tool."""
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "reports").mkdir()
        done = subprocess.run([*engine(), str(SCRIPT), PLUGIN.as_posix(), folder,
                               *map(str, more)], capture_output=True, timeout=120)
    return (done.stdout + done.stderr).decode("utf-8", "replace").splitlines()


@unittest.skipUnless(engine(), NEEDS)
class PluginRun(unittest.TestCase):
    def test_all_cases(self):
        lines = run_lua()
        self.assertEqual(lines[-1:], ["all cases were run"], "\n".join(lines[-5:]))
        cases = [line for line in lines if line.startswith(("ok ", "FAILED "))]
        self.assertGreater(len(cases), 45)
        self.assertEqual([line for line in cases if not line.startswith("ok ")], [])


if __name__ == "__main__":
    unittest.main()
