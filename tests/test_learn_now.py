"""The plugin's learn button: Lightroom is asked to close, never forced."""

import io
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from style_learner import learn_now

WINDOW = """
import sys, tkinter
root = tkinter.Tk()
root.title(sys.argv[1])
root.geometry("200x50+0+0")
root.after(20000, root.destroy)
root.mainloop()
"""


class Waiting(unittest.TestCase):
    def wait(self, running, windows=((7,),), busy=(), lock=None, patience=60):
        """running: what Windows says each time, the last one for ever."""
        def turns(values):
            values = list(values)
            return lambda *_: values.pop(0) if len(values) > 1 else values[0]

        said, asked = [], []
        busy_now = turns(busy or (False,))
        with mock.patch.object(learn_now, "lightroom_is_running", turns(running)), \
                mock.patch.object(learn_now, "main_windows", turns(windows)), \
                mock.patch.object(learn_now, "busy", busy_now), \
                mock.patch.object(learn_now, "ask_to_close", asked.append), \
                mock.patch.object(learn_now, "PATIENCE", patience):
            closed = learn_now.wait_until_closed(lock or Path("no such file"), said.append,
                                                 lambda _: None)
        return closed, asked, " ".join(said)

    def test_already_closed(self):
        self.assertEqual(self.wait([False]), (True, [], ""))

    def test_asked_once(self):
        closed, asked, said = self.wait([True, True, True, False])
        self.assertTrue(closed)
        self.assertEqual(asked, [7])
        self.assertIn("asked to close", said)

    def test_not_while_a_dialog_is_open(self):
        closed, asked, said = self.wait([True, True, True, True, False], busy=[True, True, False])
        self.assertTrue(closed)
        self.assertEqual(asked, [7])
        self.assertEqual(said.count("click Done"), 1)

    def test_stays_open(self):
        closed, asked, said = self.wait([True])
        self.assertFalse(closed)
        self.assertEqual(asked, [7])  # not again and again
        self.assertIn("nothing was learned", said)

    def test_not_sure_is_not_closed(self):
        self.assertFalse(self.wait([None], windows=((),))[0])

    def test_waits_a_little_for_the_lock_file(self):
        with tempfile.TemporaryDirectory() as folder:
            lock = Path(folder) / "x.lock"
            lock.touch()
            self.assertTrue(self.wait([False], lock=lock)[0])  # the copy then says what is wrong


class Command(unittest.TestCase):
    def run_main(self, closed, fault=None):
        config = SimpleNamespace(catalogue=Path("C:/x/y.lrcat"))
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "reports" / "log.txt"

            def learned(_):
                sys.stdout.reconfigure(errors="replace")  # as every command does
                print("learned a lot")
                if fault:
                    raise fault
                return 0

            window = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
            with mock.patch.object(learn_now, "load_config", return_value=config), \
                    mock.patch.object(learn_now, "only_one", return_value=1), \
                    mock.patch.object(learn_now, "wait_until_closed", return_value=closed), \
                    mock.patch.object(learn_now, "LOG", log), \
                    mock.patch.object(learn_now.update, "main", side_effect=learned) as update, \
                    redirect_stdout(window):
                code = learn_now.main()
            window.flush()
            return (code, update.call_count, window.buffer.getvalue().decode(),
                    log.read_text(encoding="utf-8") if log.exists() else "")

    def test_learns_when_closed(self):
        code, count, shown, kept = self.run_main(True)
        self.assertEqual((code, count), (0, 1))
        self.assertIn("learned a lot", shown)
        self.assertIn("learned a lot", kept)

    def test_a_fault_is_kept_in_the_file(self):
        code, _, shown, kept = self.run_main(True, ValueError("bad value"))
        self.assertEqual(code, 1)
        for text in (shown, kept):  # the window may be closed before it is read
            self.assertIn("ValueError: bad value", text)
            self.assertIn("Stopped by a fault in the tool", text)

    def test_nothing_when_it_stays_open(self):
        code, count, _, kept = self.run_main(False)
        self.assertEqual((code, count, kept), (1, 0, ""))


@unittest.skipUnless(sys.platform == "win32", "needs Windows")
class RealWindow(unittest.TestCase):
    def test_a_window_is_found_and_closes_by_itself(self):
        title = f"Stand-in {time.time_ns()}"
        program = subprocess.Popen([sys.executable, "-c", WINDOW, title])
        try:
            name, found, end = Path(sys.executable).name, [], time.time() + 15
            while not found and time.time() < end:
                found = learn_now.main_windows(name, title)
                time.sleep(0.2)
            self.assertEqual(len(found), 1)
            self.assertFalse(learn_now.busy(found[0]))
            learn_now.ask_to_close(found[0])
            self.assertEqual(program.wait(10), 0)  # it ended in its own way
        finally:
            if program.poll() is None:
                program.kill()

    def test_only_one_at_a_time(self):
        first = learn_now.only_one()
        self.assertIsNotNone(first)
        self.assertIsNone(learn_now.only_one())


if __name__ == "__main__":
    unittest.main()
