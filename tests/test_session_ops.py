"""核对场次状态判断：对位、遮幅、禁投区、缩幅切入与并行对位。"""
import unittest

from device_replay import load_profile, read_frames
from session_ops import DOWNSIZED, POSTPONED, SAFE_FRAME, OpsState


def make_frame(arrival, captured, source, type_, args):
    return {
        "arrival": arrival,
        "received": captured,
        "captured": captured,
        "source": source,
        "type": type_,
        "args": args,
    }


def replay(frames):
    ops = OpsState(load_profile())
    for frame in frames:
        ops.apply(frame)
    return ops


def base_frames():
    """两台装架、登记 U1=wide、遮幅生效、双机点亮 U1。"""
    return [
        make_frame(1, 0, "p1", "mount", ["b1", "M1"]),
        make_frame(2, 0, "p2", "mount", ["b2", "M2"]),
        make_frame(3, 1, "desk", "book", ["U1", "wide"]),
        make_frame(4, 2, "p1", "mask", ["b1", "k1", "applied"]),
        make_frame(5, 3, "p2", "mask", ["b2", "k2", "applied"]),
        make_frame(6, 4, "p1", "output", ["b1", "U1", "lit"]),
        make_frame(7, 5, "p2", "output", ["b2", "U1", "lit"]),
    ]


def joined(report, key):
    return "；".join(report[key])


class ArchiveScenarioTest(unittest.TestCase):
    """完整回放 data/frames.jsonl，核对两个查询结论与联调记录。"""

    @classmethod
    def setUpClass(cls):
        cls.ops = replay(read_frames())

    def test_u1_postponed_and_u2_safe(self):
        u1, u2 = self.ops.queries
        self.assertEqual((u1["session"], u1["state"]), ("U1", POSTPONED))
        self.assertEqual((u2["session"], u2["state"]), ("U2", SAFE_FRAME))
        self.assertFalse(u1["live"])
        self.assertTrue(u2["live"])

    def test_u1_reasons_cover_drift_offline_and_curtain(self):
        u1 = self.ops.queries[0]
        reasons = joined(u1, "reasons")
        self.assertIn("对位超差", reasons)      # b2 标记3 漂移 38.8cm
        self.assertIn("连接中断", reasons)      # p2 离线
        self.assertIn("实体遮挡", reasons)      # p2 被布遮挡
        self.assertIn("尚未实际切入", joined(u1, "notes"))  # 缩幅版可兑现但未切入

    def test_u2_reasons_empty_and_notes_explain_p2(self):
        u2 = self.ops.queries[1]
        self.assertEqual(u2["reasons"], [])
        notes = joined(u2, "notes")
        self.assertIn("k3", notes)     # p2 离线且 k3 未确认生效
        self.assertIn("实体遮挡", notes)

    def test_event_log_tells_the_story(self):
        messages = [e["message"] for e in self.ops.events if e["kind"] == "note"]
        self.assertTrue(any("漂移 38.8cm" in m for m in messages))
        self.assertTrue(any("window2" in m and "无已生效遮幅" in m for m in messages))
        self.assertTrue(any("k3" in m and "未生效" in m for m in messages))
        self.assertTrue(any("实体遮挡已确认" in m for m in messages))

    def test_retransmission_does_not_change_mask_state(self):
        masks = self.ops.mounts["b2"].masks
        self.assertEqual(masks["k2"].state, "applied")   # 补送（captured=9）仍是 applied
        self.assertEqual(masks["k2"].captured, 9)
        self.assertEqual(masks["k3"].state, "queued")    # 从未生效

    def test_parallel_alignment_outlook(self):
        alignment = self.ops.queries[-1]["alignment"]
        self.assertFalse(alignment["b1"]["parallel_ok"])   # b1 在播 U2
        self.assertFalse(alignment["b1"]["needs_alignment"])
        self.assertTrue(alignment["b2"]["parallel_ok"])    # b2 不在在播版本内
        self.assertTrue(alignment["b2"]["needs_alignment"])  # 且确实需要重新对位


class AlignmentTest(unittest.TestCase):
    def test_corner_drift_breaks_alignment(self):
        ops = replay(base_frames() + [
            make_frame(8, 7, "p2", "corner", ["b2", 3, 1708, 552]),
        ])
        ok, drifts = ops.alignment("b2")
        self.assertFalse(ok)
        self.assertAlmostEqual(dict(drifts)[3], 38.8, places=1)
        self.assertTrue(ops.alignment("b1")[0])
        self.assertIn("对位超差", joined(ops.evaluate_session("U1"), "reasons"))

    def test_explainable_drift_is_tolerated(self):
        ops = replay(base_frames() + [
            make_frame(8, 7, "p2", "corner", ["b2", 3, 1675, 563]),  # 漂移约 5.8cm
        ])
        self.assertTrue(ops.alignment("b2")[0])
        self.assertEqual(ops.evaluate_session("U1")["state"], SAFE_FRAME)

    def test_required_mounts_split_at_seam(self):
        ops = replay(base_frames())
        self.assertEqual(ops.required_mounts("short"), ["b1"])        # 缩幅字幕单面可容
        self.assertEqual(ops.required_mounts("wide"), ["b1", "b2"])   # 宽幅字幕跨接缝


class MaskAndProtectTest(unittest.TestCase):
    def test_wide_is_safe_while_all_faces_aligned_and_masked(self):
        ops = replay(base_frames())
        report = ops.evaluate_session("U1")
        self.assertEqual(report["state"], SAFE_FRAME)
        self.assertTrue(report["live"])
        self.assertEqual(report["reasons"], [])

    def test_queued_mask_does_not_cover_window(self):
        ops = replay(base_frames() + [
            make_frame(8, 6, "desk", "protect", ["window2", 1500, 240, 1700, 560]),
            make_frame(9, 7, "p2", "mask", ["b2", "k3", "queued"]),
        ])
        report = ops.evaluate_session("U1")
        self.assertEqual(report["state"], POSTPONED)
        self.assertIn("window2", joined(report, "reasons"))  # queued 不算生效

    def test_stale_mask_retransmission_is_ignored(self):
        ops = replay(base_frames() + [
            make_frame(8, 2, "p2", "mask", ["b2", "k2", "queued"]),  # captured 早于 applied
        ])
        self.assertEqual(ops.mounts["b2"].masks["k2"].state, "applied")


class OfflineAndCurtainTest(unittest.TestCase):
    """终端掉线且屏蔽未确认时，重新分派同位置不得引入重影或投到住户窗。"""

    def frames(self):
        return base_frames() + [
            make_frame(8, 6, "desk", "protect", ["window2", 1500, 240, 1700, 560]),
            make_frame(9, 7, "p2", "mask", ["b2", "k3", "queued"]),
            make_frame(10, 8, "p2", "link", ["offline"]),
            make_frame(11, 9, "desk", "book", ["U9", "short"]),
            make_frame(12, 10, "p1", "output", ["b1", "U9", "lit"]),
        ]

    def test_reassignment_blocked_until_physical_cover(self):
        ops = replay(self.frames())
        report = ops.evaluate_session("U9")
        self.assertEqual(report["state"], POSTPONED)
        reasons = joined(report, "reasons")
        self.assertIn("window2", reasons)   # p2 最后已知点亮，遮幅未确认
        self.assertIn("重影", reasons)      # p2 发光范围与新画幅重叠

    def test_curtain_confirmation_restores_unaffected_picture(self):
        ops = replay(self.frames() + [
            make_frame(13, 11, "hand", "curtain", ["p2", "covered"]),
        ])
        report = ops.evaluate_session("U9")
        self.assertEqual(report["state"], SAFE_FRAME)
        self.assertTrue(report["live"])


class DownsizeCutoverTest(unittest.TestCase):
    """宽幅失效后，缩幅版必须实际切入才算成立。"""

    def test_transition_holds_until_old_face_releases(self):
        frames = base_frames() + [
            make_frame(8, 7, "p2", "corner", ["b2", 3, 1708, 552]),  # b2 对位超差
        ]
        ops = replay(frames)
        # p2 仍按上一签发画幅亮着：合并核对下缩幅版也不能承诺（重影）
        interim = ops.evaluate_session("U1")
        self.assertEqual(interim["state"], POSTPONED)
        self.assertIn("重影", joined(interim, "reasons"))
        # p2 对该场次实暗后，缩幅版实际切入
        ops.apply(make_frame(9, 8, "p2", "output", ["b2", "U1", "dark"]))
        final = ops.evaluate_session("U1")
        self.assertEqual(final["state"], DOWNSIZED)
        self.assertTrue(final["live"])
        self.assertIn("对位超差", joined(final, "reasons"))  # 宽幅为何不可兑现


class QueryEdgeTest(unittest.TestCase):
    def test_unknown_session_is_postponed(self):
        ops = replay(base_frames())
        report = ops.evaluate_session("UX")
        self.assertEqual(report["state"], POSTPONED)
        self.assertIn("未登记", joined(report, "reasons"))


if __name__ == "__main__":
    unittest.main()
