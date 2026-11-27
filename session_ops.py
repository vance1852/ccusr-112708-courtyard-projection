"""在联调记录上维护现场状态，核对画幅、遮幅与场次承诺。

device_replay 只按接收顺序读出原始消息；本模块把消息解释成现场状态：

- 对位：装架四角任一标记漂移超过 max_drift_cm，该面即视为未对齐，
  继续播放不能按已对齐承诺字幕位置；布置变化不会被暗中接受为新布局。
- 遮幅：只有回报 applied 的遮幅算生效，queued 与设计图都不能替代
  现场已生效的遮幅；遮幅按各台设备分别核对。
- 禁投区：凡仍可能发光的设备（含离线但最后已知点亮的设备）都纳入
  判断；实体遮挡确认后，其发光不确定性视为被物理阻断，不受影响的
  画面可以恢复。
- 场次：登记的版本不可兑现时看缩幅版；调整一台时另一台可能仍按上一
  签发画幅亮着，两种状态合并核对禁投区与字幕完整性，缩幅版必须实际
  切入（在播回报确认）才算成立，切入前维持暂缓。

主持人查询场次时输出三种结论之一：postponed 暂缓整场、safe_frame
继续安全画幅、downsized 已按实际效果进入缩幅版。每次查询附带各装架
能否与当前节目并行对位的判断，供志愿者安排下一轮对位。
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from device_replay import ROOT, load_profile, read_frames

POSTPONED = "postponed"    # 暂缓整场
SAFE_FRAME = "safe_frame"  # 继续安全画幅
DOWNSIZED = "downsized"    # 已按实际效果进入缩幅版

STATE_LABELS = {
    POSTPONED: "暂缓整场",
    SAFE_FRAME: "继续安全画幅",
    DOWNSIZED: "缩幅版",
}


# ---------------------------------------------------------------- 几何

def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def contains(outer, inner):
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and outer[2] >= inner[2] and outer[3] >= inner[3])


def intersection(a, b):
    if not intersects(a, b):
        return None
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def subtract(a, b):
    """从矩形 a 中去掉 b，返回剩余矩形列表。"""
    cut = intersection(a, b)
    if cut is None:
        return [tuple(a)]
    x0, y0, x1, y1 = cut
    pieces = []
    if a[0] < x0:
        pieces.append((a[0], a[1], x0, a[3]))
    if x1 < a[2]:
        pieces.append((x1, a[1], a[2], a[3]))
    if a[1] < y0:
        pieces.append((x0, a[1], x1, y0))
    if y1 < a[3]:
        pieces.append((x0, y1, x1, a[3]))
    return pieces


def covered_by(target, rects):
    """target 是否被 rects 的并集完整覆盖。"""
    remaining = [tuple(target)]
    for rect in rects:
        remaining = [piece for piece in remaining for piece in subtract(piece, rect)]
        if not remaining:
            return True
    return not remaining


def bbox_of(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


# ---------------------------------------------------------------- 状态

@dataclass
class MaskState:
    state: str = "absent"      # queued / applied；只有 applied 算生效
    captured: int = -1


@dataclass
class MountState:
    mount_id: str
    device: str
    marker_set: str
    corners: dict = field(default_factory=dict)          # 标记号(1起) -> (x, y)
    corner_captured: dict = field(default_factory=dict)  # 标记号 -> captured
    masks: dict = field(default_factory=dict)            # 遮幅号 -> MaskState
    output_session: str | None = None                    # 最后已知在播场次
    output_state: str = "dark"                           # lit / dark
    output_captured: int = -1


@dataclass
class DeviceState:
    name: str
    link: str = "online"
    link_captured: int = -1
    curtain: str = "uncovered"                           # covered / uncovered
    curtain_captured: int = -1
    current_mount: str | None = None


class OpsState:
    """按接收顺序解释联调消息，随时可回答场次与对位查询。"""

    def __init__(self, profile):
        self.profile = profile
        self.shows = profile["shows"]
        self.marks = profile["marks"]
        self.mask_specs = profile["masks"]
        self.max_drift = profile["max_drift_cm"]
        self.devices = {name: DeviceState(name) for name in profile["projectors"]}
        self.mounts = {}
        self.sessions = {}
        self.zones = {
            f"protected#{i}": tuple(map(int, zone))
            for i, zone in enumerate(profile["protected"])
        }
        self.events = []   # 联调记录：note（现场事件）与 query（查询结论）
        self.queries = []

    # ------------------------------------------------------------ 消息入口

    def apply(self, frame):
        handler = getattr(self, f"_on_{frame['type']}", None)
        if handler is None:
            self._log(frame, f"未知消息类型 {frame['type']}")
            return None
        return handler(frame)

    def _device(self, name):
        return self.devices.setdefault(name, DeviceState(name))

    def _log(self, frame, message):
        self.events.append({
            "kind": "note",
            "arrival": frame["arrival"],
            "message": message,
        })

    def _on_mount(self, frame):
        mount_id, marker_set = frame["args"]
        device = self._device(frame["source"])
        previous = self.mounts.get(device.current_mount or "")
        if previous and previous.output_state == "lit":
            self._log(frame, f"设备 {device.name} 在播 {previous.output_session} 期间"
                             f"重新装架为 {mount_id}，原画幅承诺失效")
        self.mounts[mount_id] = MountState(mount_id, device.name, marker_set)
        device.current_mount = mount_id
        self._log(frame, f"装架 {mount_id} 登记到设备 {device.name}（标记组 {marker_set}）")

    def _on_corner(self, frame):
        mount_id, marker_no, x, y = frame["args"]
        mount = self.mounts.get(mount_id)
        if mount is None:
            self._log(frame, f"对位点指向未知装架 {mount_id}，已忽略")
            return
        marker_no = int(marker_no)
        if frame["captured"] < mount.corner_captured.get(marker_no, -1):
            return  # 旧时刻的补送，不覆盖较新状态
        mount.corners[marker_no] = (int(x), int(y))
        mount.corner_captured[marker_no] = frame["captured"]
        drift = self._drift(mount, marker_no)
        if drift is not None and drift > self.max_drift:
            self._log(frame, f"装架 {mount_id} 标记{marker_no} 漂移 {drift:.1f}cm "
                             f"超出 {self.max_drift}cm，该面不再视为已对齐")

    def _on_mask(self, frame):
        mount_id, mask_id, state = frame["args"]
        spec = self.mask_specs.get(mask_id)
        if spec is None:
            self._log(frame, f"未知遮幅 {mask_id}，已忽略")
            return
        if spec["mount"] != mount_id:
            self._log(frame, f"遮幅 {mask_id} 属于装架 {spec['mount']}，"
                             f"回报却挂在 {mount_id}")
        mount = self.mounts.get(mount_id)
        if mount is None:
            self._log(frame, f"遮幅回报指向未知装架 {mount_id}，已忽略")
            return
        mask = mount.masks.setdefault(mask_id, MaskState())
        if frame["captured"] < mask.captured:
            return  # 旧时刻的补送，不回退较新状态
        mask.state = state
        mask.captured = frame["captured"]
        if state != "applied":
            self._log(frame, f"遮幅 {mask_id} 状态为 {state}，未生效，"
                             f"不能据此判断禁投区")

    def _on_output(self, frame):
        mount_id, session, state = frame["args"]
        mount = self.mounts.get(mount_id)
        if mount is None:
            self._log(frame, f"输出回报指向未知装架 {mount_id}，已忽略")
            return
        if frame["captured"] < mount.output_captured:
            return
        mount.output_captured = frame["captured"]
        if state == "lit":
            mount.output_session = session
            mount.output_state = "lit"
        elif state == "dark":
            if mount.output_session == session:
                mount.output_state = "dark"
        else:
            self._log(frame, f"装架 {mount_id} 输出状态 {state} 无法解释")
        self._audit_emitters(frame)

    def _on_link(self, frame):
        device = self._device(frame["source"])
        state = frame["args"][0]
        if frame["captured"] < device.link_captured:
            return
        device.link = state
        device.link_captured = frame["captured"]
        if state != "online":
            mount = self.mounts.get(device.current_mount or "")
            pending = sorted(mid for mid, ms in (mount.masks.items() if mount else [])
                             if ms.state != "applied")
            extra = f"，遮幅 {'、'.join(pending)} 尚未确认生效" if pending else ""
            self._log(frame, f"设备 {device.name} 连接中断{extra}，"
                             f"最后已知输出按仍在发光处理")

    def _on_curtain(self, frame):
        device = self._device(frame["args"][0])
        state = frame["args"][1]
        if frame["captured"] < device.curtain_captured:
            return
        device.curtain = state
        device.curtain_captured = frame["captured"]
        if state == "covered":
            self._log(frame, f"设备 {device.name} 实体遮挡已确认，"
                             f"受其影响的画面可恢复")
        else:
            self._audit_emitters(frame)  # 撤除遮挡后重新暴露，需重新核对

    def _on_protect(self, frame):
        zone_id, left, top, right, bottom = frame["args"]
        self.zones[zone_id] = (int(left), int(top), int(right), int(bottom))
        self._audit_emitters(frame)

    def _on_book(self, frame):
        session, show_id = frame["args"]
        self.sessions[session] = show_id
        if show_id not in self.shows:
            self._log(frame, f"场次 {session} 登记的节目 {show_id} 不在配置中")
        else:
            self._log(frame, f"场次 {session} 登记节目 {show_id}")

    def _on_query(self, frame):
        report = self.evaluate_session(frame["args"][0])
        report["arrival"] = frame["arrival"]
        self.queries.append(report)
        self.events.append(report)
        return report

    # ------------------------------------------------------------ 现场状态

    def _drift(self, mount, marker_no):
        reference = self.marks[mount.marker_set]
        if not 1 <= marker_no <= len(reference):
            return None
        ref = reference[marker_no - 1]
        got = mount.corners.get(marker_no, tuple(ref))
        return math.hypot(got[0] - ref[0], got[1] - ref[1])

    def alignment(self, mount_id):
        """(是否对齐, [(标记号, 漂移cm)])。未回报的标记按装架声明的参考位置计。"""
        mount = self.mounts[mount_id]
        reference = self.marks[mount.marker_set]
        drifts = []
        ok = True
        for idx, ref in enumerate(reference, start=1):
            got = mount.corners.get(idx, tuple(ref))
            dist = round(math.hypot(got[0] - ref[0], got[1] - ref[1]), 1)
            drifts.append((idx, dist))
            if dist > self.max_drift:
                ok = False
        return ok, drifts

    def current_mounts(self):
        """设备名 -> 当前装架。"""
        result = {}
        for name, device in self.devices.items():
            mount = self.mounts.get(device.current_mount or "")
            if mount is not None:
                result[name] = mount
        return result

    def mount_bbox(self, mount):
        reference = self.marks[mount.marker_set]
        points = [mount.corners.get(idx, tuple(ref))
                  for idx, ref in enumerate(reference, start=1)]
        return bbox_of(points)

    def device_emitting(self, name):
        """设备是否仍可能发光：最后已知点亮且未被实体遮挡。离线不改变最后已知状态。"""
        device = self.devices[name]
        if device.curtain == "covered":
            return False
        mount = self.mounts.get(device.current_mount or "")
        return bool(mount and mount.output_state == "lit")

    def _emitting_mounts(self):
        return {name: self.mounts[self.devices[name].current_mount]
                for name in self.devices if self.device_emitting(name)}

    def _applied_mask_rects(self, mount):
        rects = []
        for mask_id, mask in mount.masks.items():
            spec = self.mask_specs.get(mask_id)
            if mask.state == "applied" and spec:
                rects.extend(tuple(map(int, bounds)) for bounds in spec["wall_bounds"])
        return rects

    def _audit_emitters(self, frame):
        """合并核对当前所有可能发光的设备：禁投区覆盖与跨机重影。"""
        emitting = self._emitting_mounts()
        for name, mount in emitting.items():
            box = self.mount_bbox(mount)
            masks = self._applied_mask_rects(mount)
            for zone_id, zone in self.zones.items():
                piece = intersection(zone, box)
                if piece is not None and not any(contains(m, piece) for m in masks):
                    self._log(frame, f"禁投区 {zone_id} 在设备 {name} 发光范围内，"
                                     f"且无已生效遮幅覆盖")
        for first, second in combinations(sorted(emitting), 2):
            ma, mb = emitting[first], emitting[second]
            if (ma.output_session != mb.output_session
                    and intersects(self.mount_bbox(ma), self.mount_bbox(mb))):
                self._log(frame, f"设备 {first}（{ma.output_session}）与设备 {second}"
                                 f"（{mb.output_session}）发光范围重叠，可能重影")

    # ------------------------------------------------------------ 画幅判断

    def required_mounts(self, show_id):
        """播出该版本所需的装架组合：字幕占区必须被装架包围盒的并集完整覆盖。

        逻辑画幅的安全区域（字幕占区）与墙上真正能看到的区域分开核对；
        这里先求覆盖字幕的最小装架组合，可见性在 version_report 中核对。
        """
        subtitle = tuple(self.shows[show_id]["subtitle_bounds"])
        mounts = [(m.mount_id, self.mount_bbox(m)) for m in self.current_mounts().values()]
        for mount_id, box in mounts:  # 单面能完整放下字幕时优先单面（缩幅版）
            if contains(box, subtitle):
                return [mount_id]
        involved = [(mid, box) for mid, box in mounts if intersects(box, subtitle)]
        if involved and covered_by(subtitle, [box for _, box in involved]):
            return sorted(mid for mid, _ in involved)
        return None

    def version_report(self, show_id, session):
        """核对某节目版本当前能否安全公开。返回 {"ok", "required", "reasons"}。"""
        show = self.shows[show_id]
        subtitle = tuple(show["subtitle_bounds"])
        reasons = []
        required = self.required_mounts(show_id)
        if required is None:
            return {"ok": False, "required": None,
                    "reasons": [f"字幕占区 {list(subtitle)} 无法由当前装架组合完整覆盖"]}
        ok = True
        boxes = []
        for mount_id in required:
            mount = self.mounts[mount_id]
            device = self.devices[mount.device]
            aligned, drifts = self.alignment(mount_id)
            if not aligned:
                ok = False
                bad = "、".join(f"标记{idx} 偏 {dist}cm"
                                for idx, dist in drifts if dist > self.max_drift)
                reasons.append(f"装架 {mount_id} 对位超差（{bad}），该面不能视为已对齐")
            if device.link != "online":
                ok = False
                reasons.append(f"设备 {mount.device} 连接中断，装架 {mount_id} 状态无法确认")
            if device.curtain == "covered":
                ok = False
                reasons.append(f"设备 {mount.device} 被实体遮挡，装架 {mount_id} 的画面无法公开")
            boxes.append(self.mount_bbox(mount))
        frame_box = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                     max(b[2] for b in boxes), max(b[3] for b in boxes))
        if show.get("needs_complete_subtitles", True):
            for zone_id, zone in self.zones.items():
                if intersects(subtitle, zone):
                    ok = False
                    reasons.append(f"字幕占区与禁投区 {zone_id} 相交，公开时字幕会残缺")
        # 组合里每一台仍可能发光的设备都纳入判断，不限于本版本所需的面
        for name, mount in self._emitting_mounts().items():
            box = self.mount_bbox(mount)
            masks = self._applied_mask_rects(mount)
            for zone_id, zone in self.zones.items():
                piece = intersection(zone, box)
                if piece is not None and not any(contains(m, piece) for m in masks):
                    if mount.mount_id in required or intersects(box, frame_box):
                        ok = False
                        reasons.append(f"设备 {name} 仍可能发光，禁投区 {zone_id} "
                                       f"未被其已生效遮幅覆盖")
            if mount.mount_id not in required and intersects(box, frame_box):
                ok = False
                reasons.append(f"设备 {name} 仍按 {mount.output_session} 发光"
                               f"且与本画幅重叠，存在重影风险")
        return {"ok": ok, "required": required, "reasons": reasons}

    def _mount_lighting(self, mount_id, session):
        mount = self.mounts[mount_id]
        return mount.output_state == "lit" and mount.output_session == session

    def version_in_effect(self, show_id, session):
        """该版本是否已实际切入：所需各面都在播本场次，且组合外没有面在播本场次。"""
        required = self.required_mounts(show_id)
        if not required:
            return False
        if not all(self._mount_lighting(mid, session) for mid in required):
            return False
        return not any(
            self._mount_lighting(mount.mount_id, session)
            for mount in self.current_mounts().values()
            if mount.mount_id not in required
        )

    def session_live(self, session):
        """场次当前是否有观众实际看得到的画面（点亮且未被实体遮挡）。"""
        for name, mount in self.current_mounts().items():
            if self.devices[name].curtain == "covered":
                continue
            if self._mount_lighting(mount.mount_id, session):
                return True
        return False

    def site_notes(self):
        """不影响结论但需要现场知晓的状态。"""
        notes = []
        for name in sorted(self.devices):
            device = self.devices[name]
            mount = self.mounts.get(device.current_mount or "")
            if mount is None:
                continue
            pending = sorted(mid for mid, ms in mount.masks.items()
                             if ms.state != "applied")
            if device.link != "online" and pending:
                notes.append(f"设备 {name} 离线，遮幅 {'、'.join(pending)} 尚未确认生效")
            if device.curtain == "covered":
                notes.append(f"设备 {name} 已实体遮挡，其发光不确定性被物理阻断")
        for name, mount in sorted(self._emitting_mounts().items()):
            box = self.mount_bbox(mount)
            masks = self._applied_mask_rects(mount)
            for zone_id, zone in sorted(self.zones.items()):
                piece = intersection(zone, box)
                if piece is not None and not any(contains(m, piece) for m in masks):
                    notes.append(f"禁投区 {zone_id} 正被设备 {name} 照亮且无已生效遮幅")
        return notes

    # ------------------------------------------------------------ 场次结论

    def evaluate_session(self, session):
        show_id = self.sessions.get(session)
        report = {
            "kind": "query",
            "session": session,
            "show": show_id,
            "live": self.session_live(session),
            "reasons": [],
            "notes": [],
        }
        if show_id is None or show_id not in self.shows:
            report["reasons"].append("场次未登记" if show_id is None
                                     else f"节目 {show_id} 不在配置中")
            report.update(state=POSTPONED, label=STATE_LABELS[POSTPONED],
                          alignment=self.parallel_alignment())
            return report
        booked = self.version_report(show_id, session)
        report["reasons"].extend(booked["reasons"])
        if booked["ok"]:
            state = SAFE_FRAME
        else:
            state = POSTPONED
            downsize = self.shows[show_id].get("downsize")
            if downsize is None:
                report["notes"].append("节目没有缩幅替代版本")
            else:
                fallback = self.version_report(downsize, session)
                if not fallback["ok"]:
                    report["reasons"].append(f"缩幅版 {downsize} 同样不可兑现")
                    report["reasons"].extend(fallback["reasons"])
                elif self.version_in_effect(downsize, session):
                    state = DOWNSIZED
                else:
                    required = fallback["required"] or []
                    holders = [f"装架 {mid} 在播 {self.mounts[mid].output_session or '无'}"
                               for mid in required
                               if not self._mount_lighting(mid, session)]
                    blockers = [f"装架 {m.mount_id} 仍按 {m.output_session} 登记在播"
                                for m in self.current_mounts().values()
                                if m.mount_id not in required
                                and self._mount_lighting(m.mount_id, session)]
                    details = "；".join(holders + blockers) or "状态未确认"
                    report["notes"].append(f"缩幅版 {downsize} 可兑现但尚未实际切入"
                                           f"（{details}），切入前维持暂缓")
        report.update(state=state, label=STATE_LABELS[state])
        report["notes"].extend(self.site_notes())
        report["alignment"] = self.parallel_alignment()
        return report

    # ------------------------------------------------------------ 并行对位

    def parallel_alignment(self):
        """各装架能否与当前节目并行对位（志愿者布置参考）。"""
        busy = {}
        for name, mount in self._emitting_mounts().items():
            if mount.output_session:
                busy.setdefault(mount.output_session, []).append(mount.mount_id)
        needed = set()
        for session in busy:
            show_id = self.sessions.get(session)
            if show_id is None or show_id not in self.shows:
                continue
            version = show_id
            if not self.version_in_effect(show_id, session):
                downsize = self.shows[show_id].get("downsize")
                if downsize and self.version_in_effect(downsize, session):
                    version = downsize
            needed.update(self.required_mounts(version) or [])
        result = {}
        for name, device in self.devices.items():
            mount = self.mounts.get(device.current_mount or "")
            if mount is None:
                continue
            aligned, _ = self.alignment(mount.mount_id)
            entry = {"needs_alignment": not aligned}
            if mount.mount_id in needed:
                entry["parallel_ok"] = False
                entry["reasons"] = ["该面正用于在播画面，对位会干扰公开效果"]
            else:
                entry["parallel_ok"] = True
                reasons = ["不在当前在播版本内"]
                if device.curtain == "covered":
                    reasons.append("设备已实体遮挡")
                if device.link != "online":
                    reasons.append("设备离线，需先恢复连接才能读取对位回报")
                entry["reasons"] = reasons
            result[mount.mount_id] = entry
        return result


# ---------------------------------------------------------------- 回放

def main():
    parser = argparse.ArgumentParser(
        description="回放联调记录，核对禁投区、字幕与场次状态。"
                    "输出为 JSON 行：kind=note 为现场事件，kind=query 为查询结论。")
    parser.add_argument("--root", type=Path, default=ROOT, help="含 data 目录的路径")
    parser.add_argument("--check", nargs="*", metavar="场次", default=None,
                        help="回放结束后追加查询场次（不带值则查询全部已登记场次）")
    args = parser.parse_args()
    ops = OpsState(load_profile(args.root))
    for frame in read_frames(args.root):
        ops.apply(frame)
    for event in ops.events:
        print(json.dumps(event, ensure_ascii=False))
    if args.check is not None:
        sessions = args.check or sorted(ops.sessions)
        for session in sessions:
            report = ops.evaluate_session(session)
            report["kind"] = "check"
            print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
