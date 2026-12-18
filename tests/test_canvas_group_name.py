"""The agent names the group boxes it puts on the canvas - in one or two words.

Before, every group was agent_1, agent_2, ... The name is cut here and again in
the panel (agentY-comfyuiConnect agent_layout.js cleanGroupName), so a sentence
never reaches the canvas; with no usable name the panel numbers it as before.
"""
import unittest
from pathlib import Path

from src.utils.canvas_edit import group_name

ROOT = Path(__file__).resolve().parents[1]


class GroupName(unittest.TestCase):

    def test_one_or_two_words_are_kept(self):
        self.assertEqual(group_name("Upscale"), "Upscale")
        self.assertEqual(group_name("  Face   fix "), "Face fix")
        self.assertEqual(group_name("Gesicht-Retusche Pass"), "Gesicht-Retusche Pass")

    def test_longer_names_are_cut_to_two_words(self):
        self.assertEqual(group_name("Hires fix pass for the face"), "Hires fix")
        self.assertEqual(group_name("Supercalifragilistic expialidocious"), "Supercalifragilistic")
        for text in ("a b c d e f", "x" * 80, "one, two, three."):
            got = group_name(text)
            self.assertLessEqual(len(got.split()), 2)
            self.assertLessEqual(len(got), 24)

    def test_punctuation_at_the_edges_goes(self):
        self.assertEqual(group_name('"Upscale!"'), "Upscale")

    def test_no_usable_name_means_the_panel_numbers_it(self):
        for text in ("", None, "   ", "-- ...", "agent_4", "Agent outputs"):
            self.assertEqual(group_name(text), "", text)


class Tools(unittest.TestCase):

    def setUp(self):
        self.src = (ROOT / "src" / "pipeline.py").read_text(encoding="utf-8")

    def test_both_canvas_tools_take_a_group_name_and_send_it_cut(self):
        insert = self.src.split("async def insert_workflow_into_canvas(", 1)[1].split("@_tool", 1)[0]
        self.assertIn('group_name: str = ""', insert.split(")", 1)[0])
        self.assertIn("_ce.group_name(group_name)", insert)
        self.assertIn('"name": _gname', insert)
        edit = self.src.split("async def edit_canvas_graph(", 1)[1].split("@_tool", 1)[0]
        self.assertIn('group_name: str = ""', edit.split(")", 1)[0])
        self.assertIn('"group_name": _ce.group_name(group_name)', edit)


if __name__ == "__main__":
    unittest.main()
