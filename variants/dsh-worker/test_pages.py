import unittest
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace

from page_tool import read_pages


class PageToolTest(unittest.TestCase):
    def test_rejects_entire_request_before_rendering(self):
        render = Mock()
        extract = Mock()
        for pages in ([], [True], [8, 7], [8, 8], ["8"]):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                read_pages(Path("paper.pdf"), {8}, pages, render=render, extract=extract)
        render.assert_not_called()
        extract.assert_not_called()

    def test_preserves_page_order_and_image_pairing(self):
        render = Mock(return_value={
            8: "data:image/png;base64,AA==",
            9: "data:image/png;base64,AQ==",
        })
        extract = Mock(return_value=[SimpleNamespace(page_number=8, text="eight"),
                                     SimpleNamespace(page_number=9, text="nine")])
        blocks = read_pages(Path("paper.pdf"), {8, 9}, [9, 8], render=render, extract=extract)
        extract.assert_called_once_with(Path("paper.pdf"))
        self.assertEqual([b.get("text", b.get("data")) for b in blocks],
                         ["PDF page 9\nnine", "AQ==", "PDF page 8\neight", "AA=="])
