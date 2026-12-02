# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/sync.py — ดึงโค้ดใหม่โดยไม่ติดไฟล์ผลที่เพิ่งรัน

ทำไมย้ายจาก .bat มาเป็น Python
---------------------------------------------------------------------------
เวอร์ชันแรกเขียนเป็น batch ล้วน แล้วพังบนเครื่องจริง 1 ธ.ค. 2569

    '-no-edit' is not recognized as an internal or external command
    : was unexpected at this time.
    เจอ conflict กำลังดูว่าอยู่ที่ไฟล์ไหน      <- ขึ้นทั้งที่ merge สำเร็จ

cmd.exe ที่ตั้ง chcp 65001 พร้อมข้อความไทย ไปป์ และ for /f ซ้อน if
ทำให้ตัวแปลคำสั่งอ่านผิด บล็อกจัดการ conflict จึงทำงานทั้งที่ไม่มี conflict

และ batch เขียนเทสต์ไม่ได้เลย ความผิดพลาดจึงไปโผล่บนเครื่องผู้ใช้เสมอ
ตรรกะทั้งหมดจึงย้ายมาอยู่ใน Python ซึ่งโครงงานนี้ต้องมีอยู่แล้ว
ส่วนไฟล์ .bat เหลือหน้าที่เดียวคือเรียก python
"""

from __future__ import annotations

import pytest

from src.sync import GENERATED_PREFIXES, classify_conflicts, is_generated


# ===========================================================================
# 1. แยกไฟล์ผล ออกจากซอร์สโค้ด
# ===========================================================================

@pytest.mark.parametrize("path", [
    "data/processed/ml_benchmark.json",
    "data/processed/chembl/RAF1_ic50.csv",
    "figures/fig_pareto.png",
    "figures/คำอธิบายรูป.md",
    "db/ysc.sqlite",
])
def test_generated_outputs_are_recognised(path):
    """ไฟล์ผลที่คำสั่งเขียนทับใหม่ทุกครั้ง"""
    assert is_generated(path)


@pytest.mark.parametrize("path", [
    "src/rank_results.py",
    "config/config.yaml",
    "tests/test_rank_results.py",
    "README.md",
    "scripts/sync.bat",
    "receptors/craf_model.pdbqt",
])
def test_source_files_are_not_treated_as_generated(path):
    """
    🔴 ซอร์สโค้ดต้องไม่ถูกแก้ conflict ให้อัตโนมัติเด็ดขาด

    การเลือกฝั่งให้เองในไฟล์โค้ดคือการทิ้งงานของใครคนหนึ่งโดยไม่มีใครเห็น
    """
    assert not is_generated(path)


def test_a_path_that_merely_contains_a_generated_folder_name_is_not_generated():
    """ต้องเทียบจากต้นทาง ไม่ใช่หาคำที่ไหนก็ได้ในเส้นทาง"""
    assert not is_generated("src/data/processed/helper.py")
    assert not is_generated("tests/figures/test_helper.py")


def test_windows_backslash_paths_are_handled():
    """git คืนเส้นทางด้วย / เสมอ แต่กันไว้เผื่อมีใครส่งแบบ Windows มา"""
    assert is_generated("data\\processed\\ranking.csv")
    assert is_generated("figures\\fig_mmp.svg")


# ===========================================================================
# 2. ตัดสินใจว่าจะแก้เองหรือหยุด
# ===========================================================================

def test_conflicts_only_in_generated_files_can_be_resolved():
    auto, stop = classify_conflicts([
        "data/processed/ml_benchmark.json",
        "figures/fig_pareto.png",
    ])
    assert auto == ["data/processed/ml_benchmark.json", "figures/fig_pareto.png"]
    assert stop == []


def test_any_source_conflict_stops_everything():
    """
    🔴 มีไฟล์โค้ดปนมาแม้ไฟล์เดียว ต้องหยุดทั้งหมด

    ห้ามแก้ไฟล์ผลให้เองแล้วปล่อยไฟล์โค้ดค้างไว้ครึ่ง ๆ กลาง ๆ
    เพราะผู้ใช้จะเหลือ repo ที่อยู่ระหว่าง merge โดยไม่รู้ว่าต้องทำอะไรต่อ
    """
    auto, stop = classify_conflicts([
        "data/processed/ranking.csv",
        "src/rank_results.py",
    ])
    assert stop == ["src/rank_results.py"]
    assert auto == [], "ถ้าต้องหยุด ห้ามแก้อะไรเลย"


def test_no_conflicts_means_nothing_to_do():
    assert classify_conflicts([]) == ([], [])


def test_generated_prefixes_are_the_three_output_folders():
    """รายการนี้ต้องตรงกับโฟลเดอร์ผลลัพธ์จริงของโครงงาน"""
    assert set(GENERATED_PREFIXES) == {"data/processed/", "figures/", "db/"}


# ===========================================================================
# 3. ตัวเรียกฝั่ง Windows
# ===========================================================================

def test_bat_file_only_calls_python():
    """
    ไฟล์ .bat ต้องไม่มีตรรกะเหลืออยู่

    ตรรกะใน batch เขียนเทสต์ไม่ได้ ความผิดพลาดจึงไปโผล่บนเครื่องผู้ใช้
    """
    from pathlib import Path

    bat = Path(__file__).resolve().parent.parent / "scripts" / "sync.bat"
    text = "\n".join(
        ln for ln in bat.read_text(encoding="utf-8").splitlines()
        if not ln.strip().lower().startswith("rem"))

    assert "src.cli sync" in text or "src.sync" in text, "ต้องเรียก python"
    for forbidden in ("git pull", "git checkout", "git commit", "for /f", "goto"):
        assert forbidden not in text, "ยังมีตรรกะ {} ค้างอยู่ใน .bat".format(forbidden)


def test_cli_knows_the_step():
    from src.cli import STEPS
    assert "sync" in {name for name, _m, _d in STEPS}


# ===========================================================================
# 4. ชื่อไฟล์ภาษาไทยที่ git หนีอักขระให้
# ===========================================================================

def test_git_quoted_thai_filename_is_still_recognised():
    """
    🔴 git หนีอักขระที่ไม่ใช่ ASCII แล้วครอบด้วยเครื่องหมายคำพูด

    เคสจริง 1 ธ.ค. 2569: conflict ที่ figures/คำอธิบายรูป.md
    git diff --name-only คืนค่ามาเป็น

        "figures/\\340\\270\\204\\340\\270\\263\\340\\270\\255..."

    ชื่อจึงไม่ขึ้นต้นด้วย figures/ โค้ดเลยคิดว่าเป็นซอร์สโค้ด แล้วหยุด
    ทั้งที่เป็นไฟล์ผลที่แก้ conflict ให้เองได้

    ผลคือผู้ใช้ติดค้างอยู่กลาง merge โดยไม่มีทางไปต่อ
    """
    quoted = ('"figures/\\340\\270\\204\\340\\270\\263\\340\\270\\255'
              '\\340\\270\\230\\340\\270\\264\\340\\270\\232\\340\\270\\262'
              '\\340\\270\\242\\340\\270\\243\\340\\270\\271\\340\\270\\233.md"')
    assert is_generated(quoted), "ต้องรู้ว่าเป็นไฟล์ใน figures/"


def test_quoted_source_path_still_stops_everything():
    """ชื่อไฟล์โค้ดที่ถูกครอบด้วยเครื่องหมายคำพูด ก็ยังต้องหยุด"""
    assert not is_generated('"src/figures.py"')
    _auto, stop = classify_conflicts(['"src/figures.py"',
                                      "data/processed/ranking.csv"])
    assert stop == ['"src/figures.py"']


def test_unquoting_handles_escaped_characters():
    """ถอดรหัสที่ git ใช้ได้ถูกต้อง ทั้งเลขฐานแปดและอักขระหนี"""
    from src.sync import unquote_git_path

    assert unquote_git_path("src/figures.py") == "src/figures.py"
    assert unquote_git_path('"figures/\\340\\270\\204.md"').startswith("figures/")
    assert unquote_git_path('"a\\"b.txt"') == 'a"b.txt'
    assert unquote_git_path('"tab\\there.txt"') == "tab\there.txt"


# ===========================================================================
# 5. ส่งผลขึ้น GitHub ด้วย ไม่ใช่ดึงลงมาฝ่ายเดียว
# ===========================================================================

class FakeGit:
    """
    จำลอง git แบบจดลำดับคำสั่งที่ถูกเรียก

    returncodes: map จากคำแรก ๆ ของคำสั่ง -> returncode ที่จะคืน
    """

    def __init__(self, ahead=0, push_rc=0):
        self.calls: list[tuple[str, ...]] = []
        self.ahead = ahead
        self.push_rc = push_rc

    def __call__(self, *args, check=False):
        import subprocess
        self.calls.append(args)
        out, rc = "", 0
        if args[:2] == ("rev-list", "--count"):
            out = "{}\n".format(self.ahead)
        elif args[0] == "push":
            rc = self.push_rc
        return subprocess.CompletedProcess(list(args), rc, out, "")

    def words(self):
        return [a[0] for a in self.calls]


def test_nothing_to_push_when_local_matches_github(monkeypatch):
    """ไม่มีคอมมิตใหม่ ก็ไม่ต้องยิง push ให้เสียเวลาและไม่ต้องขึ้นข้อความ"""
    from src import sync

    fake = FakeGit(ahead=0)
    monkeypatch.setattr(sync, "_git", fake)

    assert sync.push_results("origin", "main") == ("nothing", 0)
    assert "push" not in fake.words()


def test_results_are_pushed_when_local_is_ahead(monkeypatch):
    """
    🔴 sync ที่ดึงลงมาแต่ไม่ส่งขึ้น ทำให้ผลการทดลองค้างอยู่เครื่องเดียว

    เคสจริง 2 ธ.ค. 2569: scaffold-baseline วัดผลต่างการคงแกนได้ 18.0 จุด
    sync คอมมิตไฟล์ผลให้ในขั้นที่ 1 แล้วดึงโค้ดใหม่ลงมา แต่ไม่เคย push
    ผลคือ data/processed/scaffold_baseline.json ไม่เคยขึ้น GitHub เลย
    และสาขาเครื่องผู้ใช้ก็ห่างจาก origin ขึ้นทุกครั้งที่รัน sync
    ซึ่งเป็นสาเหตุที่ figures/*.svg ชน conflict ซ้ำ ๆ ทุกรอบ
    """
    from src import sync

    fake = FakeGit(ahead=3)
    monkeypatch.setattr(sync, "_git", fake)

    assert sync.push_results("origin", "main") == ("ok", 3)
    assert ("push", "origin", "HEAD:main") in fake.calls


def test_failed_push_is_reported_but_keeps_the_commits(monkeypatch, capsys):
    """
    push ไม่สำเร็จต้องบอกตรง ๆ และต้องบอกว่างานยังอยู่

    ถ้าเงียบ ผู้ใช้จะคิดว่าผลขึ้น GitHub แล้ว ทั้งที่ยังอยู่เครื่องเดียว
    """
    from src import sync

    fake = FakeGit(ahead=2, push_rc=1)
    monkeypatch.setattr(sync, "_git", fake)

    assert sync.push_results("origin", "main") == ("failed", 2)


def test_push_happens_after_pull_so_the_merge_goes_up(monkeypatch):
    """
    🔴 ลำดับต้องเป็น commit -> pull -> push

    ถ้า push ก่อน pull จะถูก GitHub ปฏิเสธเพราะสาขาตามหลังอยู่
    """
    from src import sync

    fake = FakeGit(ahead=1)
    monkeypatch.setattr(sync, "_git", fake)
    monkeypatch.setattr(sync, "stage_results", lambda: True)

    sync.main(["--skip-doctor"])

    words = fake.words()
    assert "pull" in words and "push" in words
    assert words.index("pull") < words.index("push")


# ===========================================================================
# 6. git ต้องไม่พยายามรวมไฟล์รูปทีละบรรทัด
# ===========================================================================

GITATTRIBUTES = ".gitattributes"


def _run(cwd, *args):
    import subprocess
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def test_git_never_line_merges_a_figure_into_a_mixture(tmp_path):
    """
    🔴 รูปที่ถูกรวมทีละบรรทัดจะกลายเป็นรูปที่ไม่มีใครเคยสร้าง

    .svg เป็นไฟล์ข้อความ git จึงรวมมันทีละบรรทัดเหมือนซอร์สโค้ด
    เครื่องสองเครื่องสร้างรูปเดียวกันได้ไฟล์ไม่เหมือนกัน (ดูเหตุผลด้านล่าง)
    ถ้าบรรทัดที่ต่างกันไม่ทับกันพอดี git จะ "รวมสำเร็จ" โดยไม่ขึ้น conflict
    แล้วได้ไฟล์ที่เอาครึ่งหนึ่งจากรูปหนึ่ง อีกครึ่งจากอีกรูปหนึ่ง

    นั่นคือรูปที่ไม่มีใครเคยสร้าง ไม่ตรงกับผลของเครื่องไหนเลย
    และไม่มีอะไรฟ้อง เพราะ git ถือว่าทำงานสำเร็จ

    .gitattributes สั่งไม่ให้รวมทีละบรรทัด ผลคือได้ conflict ที่ตรงไปตรงมา
    แล้ว sync เลือกทั้งไฟล์จากฝั่งใดฝั่งหนึ่ง ไม่มีทางได้ของผสม
    """
    import shutil
    from pathlib import Path

    repo = tmp_path / "r"
    repo.mkdir()
    _run(repo, "init", "-q", "-b", "main")
    _run(repo, "config", "user.email", "t@t")
    _run(repo, "config", "user.name", "t")

    shutil.copy(Path(GITATTRIBUTES), repo / ".gitattributes")
    (repo / "figures").mkdir()
    svg = repo / "figures" / "fig_x.svg"

    base = ["<svg>"] + ["<p d='{}'/>".format(i) for i in range(40)] + ["</svg>"]
    svg.write_text("\n".join(base), encoding="utf-8")
    _run(repo, "add", "-A")
    _run(repo, "commit", "-qm", "base")

    # เครื่องที่หนึ่งแก้บรรทัดต้น ๆ
    a = list(base)
    a[2] = "<p d='เครื่องที่หนึ่ง'/>"
    svg.write_text("\n".join(a), encoding="utf-8")
    _run(repo, "commit", "-qam", "a")

    # เครื่องที่สองแก้บรรทัดท้าย ๆ จากฐานเดียวกัน
    _run(repo, "checkout", "-q", "-b", "other", "HEAD~1")
    b = list(base)
    b[38] = "<p d='เครื่องที่สอง'/>"
    svg.write_text("\n".join(b), encoding="utf-8")
    _run(repo, "commit", "-qam", "b")

    _run(repo, "checkout", "-q", "main")
    _run(repo, "merge", "--no-edit", "other")

    got = svg.read_text(encoding="utf-8")
    mixed = "เครื่องที่หนึ่ง" in got and "เครื่องที่สอง" in got
    assert not mixed, "git รวมรูปจากสองเครื่องเป็นไฟล์ผสม ซึ่งไม่ใช่ผลของใครเลย"


def test_gitattributes_covers_every_generated_folder():
    """ทุกโฟลเดอร์ผลลัพธ์ที่ sync แก้ conflict ให้เอง ต้องถูกคุมไว้ด้วย"""
    from pathlib import Path

    from src.sync import GENERATED_PREFIXES

    text = Path(GITATTRIBUTES).read_text(encoding="utf-8")
    for prefix in GENERATED_PREFIXES:
        folder = prefix.rstrip("/")
        assert folder in text, "{} ไม่ได้ถูกคุมใน .gitattributes".format(folder)


# ===========================================================================
# 7. เสียงรบกวนตอน conflict ของไฟล์ผล
# ===========================================================================

class ConflictGit(FakeGit):
    """จำลอง git ที่ pull แล้วชน conflict เฉพาะไฟล์รูป"""

    FILES = ["figures/fig_{}.svg".format(n) for n in range(12)]

    def __call__(self, *args, check=False):
        import subprocess
        self.calls.append(args)
        out, err, rc = "", "", 0
        if args[0] == "pull":
            rc = 1
            out = "\n".join(
                "Auto-merging {0}\nCONFLICT (content): Merge conflict in {0}"
                .format(f) for f in self.FILES)
        elif args[:3] == ("diff", "--name-only", "--diff-filter=U"):
            out = "\n".join(self.FILES)
        elif args[:2] == ("rev-list", "--count"):
            out = "{}\n".format(self.ahead)
        elif args[0] == "push":
            rc = self.push_rc
        return subprocess.CompletedProcess(list(args), rc, out, err)


def test_auto_resolved_conflicts_are_summarised_not_dumped(monkeypatch, capsys):
    """
    🔴 conflict ของไฟล์ผลที่แก้ให้เองได้ ต้องไม่พ่นออกมา 24 บรรทัด

    เคสจริง 2 ธ.ค. 2569: ผู้ใช้เห็นคำว่า CONFLICT สิบสองครั้งเต็มจอ
    ทั้งที่เครื่องมือแก้ให้เองเรียบร้อยแล้วและไม่มีอะไรต้องทำ

    คำว่า CONFLICT ควรแปลว่า "หยุด มาดูหน่อย" ถ้ามันขึ้นทุกครั้งที่ทุกอย่าง
    ปกติ ความหมายนั้นจะหายไป แล้ววันที่ conflict จริงโผล่มาจะไม่มีใครทันเห็น

    สรุปเหลือบรรทัดเดียวพอ ส่วนรายชื่อไฟล์ยังพิมพ์ไว้ให้ตรวจได้
    """
    from src import sync

    fake = ConflictGit(ahead=1)
    monkeypatch.setattr(sync, "_git", fake)
    monkeypatch.setattr(sync, "stage_results", lambda: True)

    sync.main(["--skip-doctor"])
    text = capsys.readouterr().out

    assert "CONFLICT" not in text, "ยังพ่นข้อความ CONFLICT ของ git ออกมา"
    assert "Auto-merging" not in text
    assert "12" in text, "ต้องบอกจำนวนไฟล์ที่เอามาจาก GitHub"


def test_a_source_conflict_still_shows_everything_git_said(monkeypatch, capsys):
    """
    🔴 ถ้าต้องให้คนดู ต้องเห็นทุกบรรทัดที่ git พูด

    การสรุปมีไว้สำหรับกรณีที่เครื่องมือจัดการเองได้เท่านั้น
    พอถึงเวลาที่ต้องให้คนตัดสินใจ การซ่อนข้อมูลคือการทำให้ตัดสินใจผิด
    """
    from src import sync

    fake = ConflictGit(ahead=0)
    fake.FILES = ["src/rank_results.py"]
    monkeypatch.setattr(sync, "_git", fake)
    monkeypatch.setattr(sync, "stage_results", lambda: False)

    assert sync.main(["--skip-doctor"]) == 1
    text = capsys.readouterr().out
    assert "CONFLICT" in text, "กรณีต้องให้คนดู ต้องเห็นข้อความเต็มของ git"
    assert "src/rank_results.py" in text
