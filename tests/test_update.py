"""Learning from the newest edits in one go."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from style_learner import update


class Update(unittest.TestCase):
    def run_steps(self, codes, copy=True):
        done, said = [], []
        steps = tuple((title, (lambda t=title, c=code: done.append(t) or c))
                      for (title, _), code in zip(update.STEPS, codes))
        with mock.patch.object(update, "STEPS", steps):
            code = update.update(copy, said.append)
        return code, done, "\n".join(said)

    def test_all_steps_in_order(self):
        code, done, said = self.run_steps([0, 0, 0, 0])
        self.assertEqual(code, 0)
        self.assertEqual(done, [title for title, _ in update.STEPS])
        self.assertIn("Step 4 of 4: Learning again", said)
        self.assertLess(said.index("You can open Lightroom again"), said.index("Step 2 of 4"))
        self.assertIn("All done", said)

    def test_a_failed_step_stops_the_rest(self):
        code, done, said = self.run_steps([0, 1, 0, 0])
        self.assertEqual(code, 1)
        self.assertEqual(len(done), 2)
        self.assertIn("Stopped at step 2", said)
        self.assertNotIn("All done", said)

    def test_without_a_new_copy(self):
        code, done, said = self.run_steps([0, 0, 0, 0], copy=False)
        self.assertEqual(code, 0)
        self.assertEqual(done, [title for title, _ in update.STEPS[1:]])
        self.assertIn("Step 1 of 3: Collecting", said)
        self.assertNotIn("open Lightroom again", said)

    def test_command(self):
        with mock.patch.object(update, "update", return_value=0) as run, \
                mock.patch.object(update, "leave_note") as note:
            self.assertEqual(update.main(["--no-copy"]), 0)
            self.assertEqual(run.call_args[0][0], False)
            self.assertEqual(update.main([]), 0)
            self.assertEqual(run.call_args[0][0], True)
            self.assertEqual(note.call_count, 2)
            run.return_value = 1
            self.assertEqual(update.main([]), 1)
            self.assertEqual(note.call_count, 2)  # nothing new was learned

    def test_note_for_the_plugin(self):
        habit = SimpleNamespace(change={"Exposure2012": 0.0, "Highlights2012": 5.0,
                                        "Vibrance": -10.0})
        config = SimpleNamespace(archive=Path("x"), vibrance_change=-5)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(update, "load_config", return_value=config), \
                mock.patch.object(update.learn, "load",
                                  return_value=(None, {"": habit}, {
                                      "photos": 1234, "made": "2026-12-05T09:07:00"})):
            note = Path(folder) / "reports" / "note.txt"
            update.leave_note(note)
            text = note.read_bytes().decode()
        self.assertIn("Last learned: 5 December 2026, 09:07, from 1,234 edited photos.", text)
        self.assertIn("after Auto: Highlights +5, Vibrance -10.", text)
        self.assertIn("on top of that: Vibrance -5.", text)
        self.assertNotIn("\r", text)

    def test_each_step_calls_its_command(self):
        for (title, step), (module, name) in zip(update.STEPS, [
                (update.catalogue_copy, "main"), (update.collect, "main"),
                (update.measure, "main"), (update.learn, "main")]):
            with mock.patch.object(module, name, return_value=0) as command:
                self.assertEqual(step(), 0)
                command.assert_called_once()
        with mock.patch.object(update.collect, "main", return_value=0) as command:
            update.STEPS[1][1]()
            command.assert_called_once_with(["--all"])


if __name__ == "__main__":
    unittest.main()
