"""Actual small builds and interrupted-shard recovery; no training/GPU work."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import safe_synth_build as safe
from build_synth_coco import build_scene_group_set, build_set


class SafeBuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_fixed_plan_is_jobs_independent_and_small_count_exact(self):
        for count in (1, 2, 5, 401):
            a = safe.plan_shards(count, 123, 1, 2)
            b = safe.plan_shards(count, 123, 8, 2)
            self.assertEqual(a, b)
            self.assertEqual(sum(s["count"] for s in a), count)
        self.assertEqual(safe.plan_shards(1, 123, 4)[0]["count"], 1)

    def test_legacy_seed_mapping_is_explicit(self):
        self.assertEqual(safe.plan_shards(5, 123, 1, seed_policy="legacy-jobs-v0")[0]["seed"], 123)
        self.assertEqual([s["seed"] for s in safe.plan_shards(5, 123, 2, seed_policy="legacy-jobs-v0")], [12300, 12301])

    def test_render_environment_knobs_are_recorded(self):
        with patch.dict(os.environ, {"SYNTH_FORCE_WEIGHT": "Bold"}):
            self.assertEqual(safe.environment_versions()["render_environment"]["SYNTH_FORCE_WEIGHT"], "Bold")

    def test_path_escape_rejected(self):
        with self.assertRaises(ValueError):
            safe.within(self.root, self.root / "../escape")
        with self.assertRaises(ValueError):
            build_scene_group_set("../escape", 1, 1, self.root)

    def test_plan_only_never_renders_or_mutates_existing_set(self):
        final = self.root / "P"
        final.mkdir()
        (final / "precious.txt").write_text("original", encoding="utf-8")
        with patch("synth_panel.generate_scene_groups", side_effect=AssertionError("renderer called")):
            self.assertIsNone(build_scene_group_set("P", 1, 2, self.root, jobs=4, fresh=True, plan_only=True))
        self.assertEqual((final / "precious.txt").read_text(), "original")
        self.assertFalse(list(self.root.rglob("*.png")))

    def test_resume_rechecks_files_not_just_marker(self):
        d = self.root / "shard"
        d.mkdir()
        f = d / "file"
        f.write_text("good")
        marker = self.root / "complete.json"
        safe.atomic_json(marker, {"directory": str(d), "files": safe.hashes_under(d)})
        self.assertTrue(safe.reusable(marker))
        f.write_text("bad")
        self.assertFalse(safe.reusable(marker))

    def test_refuse_existing_and_fresh_keeps_backup(self):
        final = self.root / "P"
        final.mkdir()
        (final / "precious.txt").write_text("original")
        with self.assertRaises(FileExistsError):
            build_scene_group_set("P", 1, 991, self.root)
        coco = build_scene_group_set("P", 1, 991, self.root, fresh=True, plain_p=0)
        self.assertEqual(len(coco["images"]), 3)
        backups = list((self.root / ".backups").glob("P-*/precious.txt"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(), "original")

    def test_lcd_photo_keeps_the_blank_screen_as_an_lcd_target(self):
        coco = build_scene_group_set("LCD", 6, 70931, self.root, scene="lcd_photo",
                                     device_profile="onetouch_ultramini", plain_p=0,
                                     code_p=1, far_p=1)
        manifest = self.root / "LCD" / "manifest.jsonl"
        records = map(json.loads, manifest.read_text(encoding="utf-8").splitlines())
        rows = {row["id"]: row for row in records}
        images = {image["id"]: image["file_name"][:-4] for image in coco["images"]}
        labels = {row_id: {} for row_id in rows}
        for annotation in coco["annotations"]:
            labels[images[annotation["image_id"]]][annotation["category_id"]] = annotation["bbox"]

        self.assertEqual(len(rows), 30)
        self.assertEqual([category["name"] for category in coco["categories"]], ["band", "lcd_screen"])
        for row_id, row in rows.items():
            self.assertIn((row["w"], row["h"]), ((672, 896), (896, 672)))
            if row_id.endswith("_off"):
                normal_id = row_id[:-4] + "_pos"
                self.assertEqual(row["display_state"], "blank")
                self.assertIsNone(row["label"])
                self.assertEqual(row["glass_quad"], rows[normal_id]["glass_quad"])
                self.assertEqual(labels[row_id], {2: labels[normal_id][2]})
            elif row_id.endswith("_neg"):
                self.assertEqual(row["display_state"], "absent")
                self.assertFalse(row["lcd_present"])
                self.assertEqual(labels[row_id], {})
            elif row_id.endswith(("_code", "_far")):
                self.assertEqual(row["display_state"], "code" if row_id.endswith("_code") else "glucose")
                self.assertIsNone(row["label"])
                self.assertEqual(set(labels[row_id]), {2})
            else:
                self.assertTrue(row["lcd_present"])
                self.assertEqual(row["profile"], "onetouch_ultramini")
                self.assertEqual(set(labels[row_id]), {1, 2})

    def test_failed_publication_restores_previous_directory(self):
        final = self.root / "P"
        final.mkdir()
        (final / "precious.txt").write_text("original")
        workspace = self.root / ".P.build"
        payload = workspace / "payload"
        payload.mkdir(parents=True)
        (payload / "new.txt").write_text("new")
        rename = Path.rename
        def fail_payload(path, target):
            if path == payload:
                raise OSError("injected publish failure")
            return rename(path, target)
        with patch.object(Path, "rename", autospec=True, side_effect=fail_payload):
            with self.assertRaisesRegex(OSError, "injected publish failure"):
                safe._publish(self.root, "P", workspace, payload, True)
        self.assertEqual((final / "precious.txt").read_text(), "original")
        self.assertTrue((payload / "new.txt").is_file())

    def test_panel_existing_set_not_deleted_and_plan_only_is_nonrendering(self):
        final = self.root / "P"
        final.mkdir()
        (final / "precious.txt").write_text("original")
        with self.assertRaises(FileExistsError):
            build_set("P", 1, 91, self.root)
        with patch("synth_panel.generate", side_effect=AssertionError("renderer called")):
            self.assertIsNone(build_set("P", 1, 91, self.root, fresh=True, plan_only=True))
        self.assertTrue((final / "precious.txt").is_file())

    def test_interrupted_build_reuses_only_completed_shard(self):
        real = safe.render_shard
        completed = []
        def fail_second(request):
            if request[0]["index"] == 1:
                raise RuntimeError("injected interruption")
            completed.append(real(request))
            return completed[-1]
        with patch.object(safe, "render_shard", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "injected interruption"):
                build_scene_group_set("R", 2, 984, self.root, jobs=1, shard_size=1, plain_p=0)
        self.assertFalse((self.root / "R").exists())
        first = dict(completed[0]["files"])
        coco = build_scene_group_set("R", 2, 984, self.root, jobs=1, shard_size=1, plain_p=0, resume=True)
        self.assertEqual(len(coco["images"]), 6)
        marker = next((self.root / ".completed_builds").glob("R-*/shards/0/complete.json"))
        self.assertTrue(safe.reusable(marker))
        saved = json.loads(marker.read_text())
        self.assertEqual(saved["files"], first)
        self.assertEqual(saved["directory"], Path(completed[0]["directory"]).name)
        manifest = [json.loads(l) for l in (self.root / "R/manifest.jsonl").read_text().splitlines()]
        self.assertEqual(len(manifest), len({r["id"] for r in manifest}))

    def test_real_parallel_matches_serial_and_preserves_options(self):
        opts = dict(count=2, seed=976, out_root=self.root / "serial", shard_size=1,
                    plain_p=0, degrade_spec={"blur": (1.25, 1.25), "noise": (3, 3), "jpeg": (65, 65)},
                    roll_max=15, lowc_grain=True, wrinkle_glare_p=.1, code_p=1, far_p=1,
                    zoom_min=.4, target_mode="experimental_v2")
        a = build_scene_group_set("P", jobs=1, **opts)
        opts["out_root"] = self.root / "parallel"
        b = build_scene_group_set("P", jobs=4, **opts)
        self.assertEqual(a, b)
        for sub in ("train2017",):
            self.assertEqual(safe.hashes_under(self.root / "serial/P" / sub), safe.hashes_under(self.root / "parallel/P" / sub))
        for filename in ("manifest.jsonl", "diagnostics.jsonl", "targets_v2.jsonl"):
            self.assertEqual(safe.digest(self.root / "serial/P" / filename), safe.digest(self.root / "parallel/P" / filename))
        meta = json.loads((self.root / "parallel/P/gen_meta.json").read_text())
        self.assertEqual(meta["execution_jobs"], 4)
        self.assertEqual(meta["config"]["render_options"]["degrade_spec"]["blur"], [1.25, 1.25])
        self.assertEqual(len(meta["config"]["source_hashes"]), len(safe.source_hashes()))

    def test_actual_cli_count_one_jobs_four_and_plan_only(self):
        script = Path(__file__).with_name("build_synth_coco.py")
        common = [sys.executable, "-B", str(script), "--out", str(self.root), "--sets", "",
                  "--scene-group", "CLI:1:987", "--jobs", "4", "--degrade", "blur=1.25",
                  "--plain-p", "0", "--target-mode", "experimental_v2"]
        plan = subprocess.run(common + ["--plan-only"], capture_output=True, text=True)
        self.assertEqual(plan.returncode, 0, plan.stderr)
        self.assertFalse(list(self.root.rglob("*.png")))
        run = subprocess.run(common, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        rows = [json.loads(l) for l in (self.root / "CLI/manifest.jsonl").read_text().splitlines()]
        self.assertEqual(len({r["scene_group_id"] for r in rows}), 1)
        meta = json.loads((self.root / "CLI/gen_meta.json").read_text())
        self.assertEqual(meta["config"]["render_options"]["degrade_spec"]["blur"], [1.25, 1.25])


if __name__ == "__main__":
    unittest.main()
