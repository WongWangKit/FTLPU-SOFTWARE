"""Run from any checkout. Optional source comparison via LPU_SOURCE_XLSX."""
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import status as s


class Status(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.data = self.root / "model_status"
        shutil.copytree(s.DATA, self.data)
        self.book, self.cases = s.load(self.data)

    def case_path(self, key):
        return self.data / "cases" / (key + ".json")

    def test_parallel_updates_and_conflicting_owner(self):
        keys = ["deepseek41/prefill/DS-L0", "deepseek41/decode/DS-L0"]
        for key in keys:
            path = self.case_path(key)
            obj = s.read(path)
            obj["tracking"] = s.tracking()
            path.write_text(json.dumps(obj), encoding="utf8")
        _, baseline = s.load(self.data)
        for key, name in zip(keys, ["A", "B"]):
            s.claim(self.data, baseline, key, name, "回归验证", None, "检查输出")
        with self.assertRaisesRegex(ValueError, "已在本地"):
            s.claim(self.data, baseline, keys[0], "B", "模型分析")
        _, after = s.load(self.data)
        with self.assertRaisesRegex(ValueError, "负责人"):
            s.claim(self.data, after, keys[0], "B", "模型分析")
        for a, b in zip(baseline, after):
            if a["key"] not in keys:
                self.assertEqual(a, b)
            else:
                self.assertEqual(a["data"], b["data"])
                self.assertEqual(b["tracking"]["owner"], "AB"[keys.index(b["key"])])

    def test_missing_record(self):
        self.case_path("qwen35/Q35-L").unlink()
        with self.assertRaisesRegex(ValueError, "缺失"):
            s.load(self.data)

    def test_new_model_and_case(self):
        s.save(self.data / "groups" / "example.json", {"title": "Example"})
        args = ["status.py", "new", "extra/example", "B1-S64", "--data", str(self.data),
                "--model", "Demo", "--scope", "prefill", "--target", "LPU32",
                "--shape", "B1 S64", "--precision", "W8A16"]
        with patch("sys.argv", args):
            s.main()
            with self.assertRaisesRegex(ValueError, "已有同名"):
                s.main()
        book, cases = s.load(self.data)
        self.assertEqual(len(cases), len(self.cases)+1)
        example=next(c for c in cases if c["sheet"]=="Example")
        self.assertIsNone(example["data"]["result"])
        self.assertFalse(example["meta"])
        self.assertEqual(example["key"], "extra/example/B1-S64")

    def test_validation(self):
        c = self.cases[0]
        c["tracking"] = dict(s.tracking(), owner="A", updated="2026-01-01", stage="已验收")
        with self.assertRaisesRegex(ValueError, "验收"):
            s.validate_case({k:v for k,v in c.items() if k!="key"},
                            {"group":c["key"].rsplit("/", 1)[0]}, c["key"])
        for url in ["javascript:alert(1)", "//outside", r"\\host\share", "../bad"]:
            with self.assertRaises(ValueError):
                s.check_url(url)
        with self.assertRaises(ValueError):
            s.unique([("a", 1), ("a", 2)])
        d = dict(total_window=2, net_window=1, mxm="0% / 1%", vxm="1% / 2%", timing="")
        self.assertTrue(s.complete(d))
        for change in [dict(net_window=3),dict(mxm="100% / 101%"),dict(vxm="历史 1% / 待核")]:
            self.assertFalse(s.complete(dict(d, **change)))

    def test_active_board_keeps_source_records(self):
        view=s.active_view(self.book,self.cases)
        self.assertTrue(any(c["key"]=="qwen25/Q25-D" for c in self.cases))
        self.assertFalse(any(c["key"].startswith(("qwen25/","qwen35/")) for c in view))
        self.assertTrue(any(c["key"] == "extra/qwen_kernel/Q25-ATT32" for c in self.cases))
        self.assertFalse(any(c["key"] == "extra/qwen_kernel/Q25-ATT32" for c in view))
        self.assertTrue(any(c["key"] == "extra/qwen_kernel/Q3-DEC32" for c in view))
        self.assertTrue(all(c["data"]["target"].startswith("LPU-MAX") for c in view if c["sheet"]=="H3"))
        self.assertIn("Qwen4",{c["sheet"] for c in view})
        self.assertFalse({"Qwen2.5","Qwen3.5","部署就绪度","覆盖度矩阵"} & {s["title"] for s in self.book["sheets"]})

    def test_mixed_sheet_excludes_archived_models_only(self):
        cases = [
            {"sheet": "Kernel IR", "data": {"model": model}}
            for model in ("Qwen2.5-1.5B", "Qwen3.5", "Qwen-3.5-MoE",
                          "Qwen3", "Qwen4", "Qwen3.50", "Qwen4-3.5B")
        ]
        book = {"sheets": [{"title": "Kernel IR", "group": "extra/kernel"}]}
        view = s.active_view(book, cases)
        self.assertEqual(view, cases[3:])
        self.assertEqual(len(cases), 7)

    def test_html_links_and_embedding(self):
        self.cases[0]["tracking"]["blocker"] = "</script><script>alert(1)</script>"
        s.materialize(self.book, self.cases, s.OUT)
        html = s.render(self.book, self.cases)
        self.assertNotIn("</script><script>alert(1)", html)
        self.assertEqual(s.link("FTLPU-SOFTWARE/results/a.csv", s.OUT), "../../results/a.csv")
        self.assertEqual(s.link("outputs/report.json", s.OUT), "../../../outputs/report.json")

    def test_local_csv_only(self):
        viewer = "http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/runtime.pipeline.csv"
        with patch.object(s, "ROOT", self.root):
            local = self.root / "results"
            local.mkdir()
            out = self.root / "out"
            trace = local / "runtime.pipeline.csv"
            report = local / "pipeline.html"
            source = "FTLPU-SOFTWARE/results/pipeline.html"
            self.assertIsNone(s.link(viewer, out))
            self.assertIsNone(s.link(source, out))
            trace.write_text("cycle\n0\n")
            self.assertEqual(s.link(viewer, out), viewer)
            self.assertEqual(s.link(source, out), viewer)
            report.write_text("test")
            self.assertEqual(s.link(source, out), "../results/pipeline.html")
            trace.unlink()
            self.assertIsNone(s.link(source, out))
            self.assertIsNone(s.local_csv("../outside.csv"))
            s.materialize(self.book, self.cases, out)
            html = s.render(self.book, self.cases)
            self.assertNotIn("http://127.0.0.1:8765", html)
            self.assertNotIn("=HYPERLINK(", html)

    @unittest.skipUnless(os.getenv("LPU_SOURCE_XLSX"), "optional initial migration audit")
    def test_original(self):
        import openpyxl
        source = Path(os.environ["LPU_SOURCE_XLSX"]).resolve()
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), self.book["sha256"])
        original = openpyxl.load_workbook(source)
        # Audit the legacy import/export round trip separately from the active
        # filtered dashboard, which intentionally excludes retired models.
        from excel import export
        pristine=self.root/"import"
        s.migrate(source,pristine)
        self.book,self.cases=s.load(pristine)
        # Relative links to evidence require the workbook to be on the repo drive.
        with_out = tempfile.TemporaryDirectory(dir=s.ROOT)
        self.addCleanup(with_out.cleanup)
        target=Path(with_out.name)/"roundtrip.xlsx"
        s.materialize(self.book,self.cases,target.parent)
        export(self.book,self.cases,s.TRACK,s.FIELDS,target)
        generated = openpyxl.load_workbook(target)
        self.assertEqual(original.sheetnames, generated.sheetnames[1:])
        values = links = formulas = comments = 0

        def resolve(url, directory):
            if url.startswith("http"):
                return url
            return (directory/url).resolve()

        for sheet in original:
            updated = generated[sheet.title]
            # The archive is append-only with respect to the imported IDs.
            spec = next(s for s in self.book["sheets"] if s["title"] == sheet.title)
            added = [c["data"]["id"] for c in self.cases if c["sheet"] == sheet.title
                     and c["data"]["id"] not in spec.get("import_ids", [])]
            self.assertEqual(sheet.max_row + len(added), updated.max_row)
            self.assertEqual(added, [updated.cell(i,1).value for i in range(sheet.max_row+1, updated.max_row+1)])
            for row in sheet:
                for old in row:
                    new = updated[old.coordinate]
                    if old.value is not None:
                        values += 1
                    if old.data_type == "f":
                        a, b = s.FORMULA.fullmatch(old.value), s.FORMULA.fullmatch(new.value)
                        self.assertEqual(a[2], b[2])
                        self.assertEqual(resolve(a[1], source.parent), resolve(b[1], target.parent))
                        formulas += 1
                    elif isinstance(old.value, float):
                        self.assertAlmostEqual(old.value, new.value, delta=abs(old.value)*1e-15)
                    else:
                        self.assertEqual(old.value, new.value, (sheet.title, old.coordinate))
                    self.assertEqual(old.comment, new.comment)
                    comments += int(old.comment is not None)
                    self.assertEqual(bool(old.hyperlink), bool(new.hyperlink))
                    if old.hyperlink:
                        self.assertEqual(resolve(old.hyperlink.target, source.parent),
                                         resolve(new.hyperlink.target, target.parent))
                        links += 1
        print(f"source audit: {values} cells, {links} links, {formulas} formulas, {comments} comments")
        original.close()
        generated.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
