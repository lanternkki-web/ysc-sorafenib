# -*- coding: utf-8 -*-
"""
เทสต์ของ admet.py — SwissADME + ProTox

ไม่มีเทสต์ไหนในไฟล์นี้ต่อเน็ต ทุกตัวป้อน Fetch ปลอมเข้าไปแทน
เพราะเทสต์ที่ต้องต่อเน็ตจะพังเวลาเว็บล่ม ซึ่งไม่ใช่ความผิดของโค้ดเรา
และจะกลายเป็นการยิงเซิร์ฟเวอร์ของมหาวิทยาลัยทุกครั้งที่รัน pytest
"""

from __future__ import annotations

import csv
import json
import urllib.error
from pathlib import Path

import pytest

from src import admet
from src.errors import SetupError


# ---------------------------------------------------------------------------
# เครื่องมือช่วย
# ---------------------------------------------------------------------------

def mol(lid, smi="CCO", selected=False, reference=False):
    return admet.Molecule(lid, smi, selected=selected, reference=reference)


SWISS_HEADER = ("Molecule,Canonical SMILES,GI absorption,BBB permeant,"
                "Pgp substrate,CYP1A2 inhibitor,CYP2C19 inhibitor,"
                "CYP2C9 inhibitor,CYP2D6 inhibitor,CYP3A4 inhibitor,"
                "Bioavailability Score,Lipinski #violations,"
                "Veber #violations,Egan #violations,"
                "Leadlikeness #violations")


def swiss_csv(*rows):
    body = "\n".join(",".join(str(c) for c in r) for r in rows)
    return SWISS_HEADER + "\n" + body + "\n"


def swiss_page(result_id="123456", alert=""):
    page = ('<html><a href="results/{}/swissadme.csv">csv</a>'
            '<script>window.scrollBy(0,1000)</script>').format(result_id)
    if alert:
        page += '<script>alert("{}")</script>'.format(alert)
    return page


# ---------------------------------------------------------------------------
# การแบ่งชุด
# ---------------------------------------------------------------------------

def test_batches_never_exceed_the_limit_swissadme_states():
    ms = [mol("m%d" % i) for i in range(450)]
    groups = admet.batches(ms, admet.SWISSADME_BATCH)
    assert [len(g) for g in groups] == [200, 200, 50]
    assert admet.SWISSADME_BATCH == 200     # ตามที่ FAQ ของ SwissADME เขียนไว้


def test_batches_keeps_every_molecule_exactly_once():
    ms = [mol("m%d" % i) for i in range(77)]
    flat = [m for g in admet.batches(ms, 10) for m in g]
    assert flat == ms


def test_an_empty_list_makes_no_batches():
    assert admet.batches([], 200) == []


def test_a_batch_size_below_one_is_refused():
    with pytest.raises(ValueError):
        admet.batches([mol("a")], 0)


# ---------------------------------------------------------------------------
# 🔴 CRLF — ข้อที่ทำให้เสียเวลาไปมากที่สุด
# ---------------------------------------------------------------------------

def test_the_submission_body_separates_lines_with_crlf():
    """
    เซิร์ฟเวอร์ของ SwissADME ตัดบรรทัดด้วย \\r\\n เท่านั้น

    ถ้าส่ง \\n มันจะเห็นทั้งชุดเป็น SMILES เส้นเดียว แล้วตอบว่า
    "molecules are too large" โดยไม่คำนวณอะไร — เป็นข้อความที่ชวนให้
    เข้าใจผิดว่าโมเลกุลเราใหญ่เกิน เทสต์นี้กันไม่ให้ใครแก้กลับไปเป็น \\n
    """
    body = admet.swissadme_body([mol("A", "CCO"), mol("B", "CCC")])
    assert body == "CCO A\r\nCCC B"
    assert "\r\n" in body


def test_the_body_carries_the_ligand_id_so_results_come_back_labelled():
    body = admet.swissadme_body([mol("SOR00042", "CCO")])
    assert body == "CCO SOR00042"


def test_a_line_longer_than_the_server_accepts_is_refused_before_sending():
    long_smiles = "C" * 250
    with pytest.raises(SetupError) as exc:
        admet.swissadme_body([mol("BIG", long_smiles)])
    assert "200" in str(exc.value)


# ---------------------------------------------------------------------------
# การอ่านหน้าตอบกลับของ SwissADME
# ---------------------------------------------------------------------------

def test_the_result_folder_id_is_read_from_the_page():
    assert admet.swissadme_result_id(swiss_page("987")) == "987"


def test_no_result_folder_reads_as_empty_not_as_a_crash():
    assert admet.swissadme_result_id("<html>nothing</html>") == ""


def test_only_the_alert_the_server_appended_counts_as_a_refusal():
    """
    หน้าเว็บมี alert() อยู่ในสคริปต์ปกติหลายอัน เช่นข้อความของปุ่ม Run

    ถ้าจับ alert() ทุกอันในหน้า ทุกคำขอจะดูเหมือนถูกปฏิเสธ ทั้งที่สำเร็จ
    """
    normal = ('<script>function f(){alert("Please, provide at least one '
              'SMILES");}</script>' + swiss_page("1"))
    assert admet.swissadme_alert(normal) == ""

    refused = swiss_page("1", alert="You are submitting molecules that are too large.")
    assert "too large" in admet.swissadme_alert(refused)


def test_the_csv_keeps_the_columns_the_flags_need():
    text = swiss_csv(["A", "CCO", "Low", "No", "Yes",
                      "No", "No", "No", "No", "Yes",
                      "0.55", "0", "0", "0", "0"])
    rows = admet.parse_swissadme_csv(text)
    assert rows[0]["ligand_id"] == "A"
    assert rows[0]["GI absorption"] == "Low"
    assert rows[0]["Pgp substrate"] == "Yes"
    for col in admet.SWISSADME_KEEP:
        assert col in rows[0]


def test_an_empty_csv_reads_as_no_rows():
    assert admet.parse_swissadme_csv(SWISS_HEADER + "\n") == []


# ---------------------------------------------------------------------------
# การอ่านหน้าผลของ ProTox
# ---------------------------------------------------------------------------

PROTOX_PAGE = """
<html><body>
<table><td>Predicted LD50: <b>800</b>mg/kg</td>
<td>Predicted Toxicity Class: <b>4</b></td>
<td>Average similarity: <b>53.45</b>%</td>
<td>Prediction accuracy: <b>67.38</b>%</td></table>
<script>var server_id='17967766032275';</script>
</body></html>
"""


def test_the_protox_page_gives_ld50_class_and_how_much_to_trust_it():
    got = admet.parse_protox_page(PROTOX_PAGE)
    assert got["ld50_mg_per_kg"] == "800"
    assert got["tox_class"] == "4"
    assert got["similarity_pct"] == "53.45"
    assert got["accuracy_pct"] == "67.38"


def test_similarity_and_accuracy_are_kept_not_only_the_ld50():
    """
    ProTox ทำนายจากสารที่คล้ายกันในชุดฝึก

    ถ้ารายงาน LD50 เปล่า ๆ ตัวเลขจะดูแน่นอนกว่าความจริง ความคล้ายกับ
    ความแม่นจึงต้องติดมาด้วยทุกแถว ไม่ใช่ของเสริม
    """
    got = admet.parse_protox_page(PROTOX_PAGE)
    assert got["similarity_pct"]
    assert got["accuracy_pct"]


def test_a_page_without_an_ld50_reads_as_empty():
    got = admet.parse_protox_page("<html>nothing here</html>")
    assert got["ld50_mg_per_kg"] == ""


def test_the_server_id_is_read_from_the_page():
    assert admet.protox_server_id(PROTOX_PAGE) == "17967766032275"


def test_model_json_becomes_active_or_inactive():
    text = json.dumps({"dili": {"Prediction": "1.0", "Probability": "0.82"},
                       "mutagen": {"Prediction": "0.0", "Probability": "0.91"}})
    got = admet.parse_protox_models(text)
    assert got["dili"] == {"prediction": "Active", "probability": "0.82"}
    assert got["mutagen"]["prediction"] == "Inactive"


def test_broken_model_json_reads_as_no_models_not_as_a_crash():
    assert admet.parse_protox_models("<html>500 error</html>") == {}
    assert admet.parse_protox_models("[1,2,3]") == {}


# ---------------------------------------------------------------------------
# ธงเตือน
# ---------------------------------------------------------------------------

def swiss_row(**over):
    row = {c: "No" for c in admet.SWISSADME_KEEP}
    row.update({"GI absorption": "High", "Bioavailability Score": "0.55",
                "Lipinski #violations": "0"})
    row.update(over)
    return row


def test_low_gi_absorption_raises_its_flag():
    f = admet.risk_flags(swiss_row(**{"GI absorption": "Low"}), None)
    assert f["gi_low"] is True


def test_high_gi_absorption_does_not():
    f = admet.risk_flags(swiss_row(**{"GI absorption": "High"}), None)
    assert f["gi_low"] is False


def test_three_inhibited_cyps_raise_the_flag_but_two_do_not():
    two = swiss_row(**{"CYP1A2 inhibitor": "Yes", "CYP3A4 inhibitor": "Yes"})
    three = dict(two, **{"CYP2C9 inhibitor": "Yes"})
    assert admet.risk_flags(two, None)["cyp_many"] is False
    assert admet.risk_flags(three, None)["cyp_many"] is True


def test_the_bioavailability_cutoff_is_not_inclusive_at_the_common_value():
    """
    0.55 เป็นค่าที่ SwissADME คืนมาบ่อยที่สุด (เกือบทุกโมเลกุลที่ผ่าน Lipinski)

    ถ้าเกณฑ์เป็น <= 0.55 โมเลกุลเกือบทั้งคลังจะติดธงนี้ แล้วธงจะไร้ความหมาย
    """
    assert admet.risk_flags(swiss_row(**{"Bioavailability Score": "0.55"}),
                            None)["bioavail_low"] is False
    assert admet.risk_flags(swiss_row(**{"Bioavailability Score": "0.17"}),
                            None)["bioavail_low"] is True


def test_an_unreadable_score_does_not_raise_the_flag():
    assert admet.risk_flags(swiss_row(**{"Bioavailability Score": ""}),
                            None)["bioavail_low"] is False


def test_tox_class_one_to_three_raises_the_flag_and_four_to_six_do_not():
    for cls in ("1", "2", "3", "I", "II", "III"):
        assert admet.risk_flags(None, {"tox_class": cls})["tox_class_high"] is True
    for cls in ("4", "5", "6"):
        assert admet.risk_flags(None, {"tox_class": cls})["tox_class_high"] is False


def test_a_model_below_the_confidence_floor_does_not_raise_its_flag():
    """
    หน้าเว็บของ ProTox เองระบายสีเตือนเมื่อความเชื่อมั่นต่ำกว่า 0.7

    ถ้าเรานับ Active ที่ความเชื่อมั่น 0.51 เป็นธง ก็เท่ากับรายงานการเดา
    """
    weak = {"models": {"dili": {"prediction": "Active", "probability": "0.55"}}}
    strong = {"models": {"dili": {"prediction": "Active", "probability": "0.71"}}}
    assert admet.risk_flags(None, weak)["hepatotoxic"] is False
    assert admet.risk_flags(None, strong)["hepatotoxic"] is True


# ---------------------------------------------------------------------------
# 🔴 "ยังไม่มีผล" ต้องไม่ถูกนับเป็น "ไม่ติดธง"
# ---------------------------------------------------------------------------

def test_a_flag_with_no_data_is_none_not_false():
    """
    "ยังไม่ได้ส่งไปคำนวณ" กับ "ส่งแล้วไม่ติดธง" ไม่ใช่เรื่องเดียวกัน

    ถ้ายุบสองอย่างนี้เป็น False ตัวเลขสรุปจะบอกว่าไม่มีโมเลกุลไหนติดธง
    ทั้งที่เราแค่ยังไม่ได้ส่งไปเลย ซึ่งเป็นการรายงานที่ผิด
    """
    f = admet.risk_flags(None, None)
    assert all(v is None for v in f.values())
    assert admet.count_flags(f) == 0


def test_protox_flags_stay_unknown_when_only_swissadme_ran():
    f = admet.risk_flags(swiss_row(), None)
    assert f["gi_low"] is False            # ส่งไปแล้ว รู้คำตอบ
    assert f["hepatotoxic"] is None        # ยังไม่ได้ส่ง ไม่รู้


def test_the_summary_counts_unknown_separately_from_not_flagged():
    rows = admet.merge_rows(
        [mol("A"), mol("B")],
        {"A": swiss_row(**{"GI absorption": "Low"})},     # B ยังไม่มีผล
        {})
    s = admet.summarise(rows)
    assert s["flags_all"]["gi_low"] == {"n_known": 1, "n_flagged": 1, "pct": 100.0}
    assert s["n_with_swissadme"] == 1


# ---------------------------------------------------------------------------
# การรวมตาราง
# ---------------------------------------------------------------------------

def test_every_molecule_gets_a_row_even_without_any_result():
    rows = admet.merge_rows([mol("A"), mol("B"), mol("C")], {}, {})
    assert [r["ligand_id"] for r in rows] == ["A", "B", "C"]
    assert all(r["swissadme"] == 0 and r["protox"] == 0 for r in rows)


def test_the_row_says_which_services_answered():
    rows = admet.merge_rows([mol("A")], {"A": swiss_row()},
                            {"A": {"tox_class": "4"}})
    assert rows[0]["swissadme"] == 1
    assert rows[0]["protox"] == 1


def test_model_predictions_land_in_their_own_columns():
    protox = {"A": {"tox_class": "4", "models": {
        "dili": {"prediction": "Active", "probability": "0.8"}}}}
    rows = admet.merge_rows([mol("A")], {}, protox)
    assert rows[0]["protox_dili"] == "Active"
    assert rows[0]["protox_dili_p"] == "0.8"


def test_n_flags_counts_only_raised_flags():
    swiss = {"A": swiss_row(**{"GI absorption": "Low",
                               "Bioavailability Score": "0.17"})}
    rows = admet.merge_rows([mol("A")], swiss, {})
    assert rows[0]["n_flags"] == 2


# ---------------------------------------------------------------------------
# 🔴 ซอราเฟนิบต้องอยู่ในชุดเดียวกันเสมอ
# ---------------------------------------------------------------------------

def test_sorafenib_is_always_part_of_the_set():
    s = admet.sorafenib()
    assert s.smiles == admet.SORAFENIB_SMILES
    assert s.selected and s.reference


def test_the_report_names_the_flags_sorafenib_itself_raises():
    """
    ถ้าซอราเฟนิบติดธงเดียวกัน ธงนั้นไม่ใช่หลักฐานว่าอนุพันธ์แย่

    ซอราเฟนิบเป็นยาที่ใช้รักษาคนจริง รายงานจึงต้องพูดเรื่องนี้เอง
    ไม่ใช่ปล่อยให้คนอ่านไปสรุปเองว่า "40% ติดธงพิษต่อตับ" แปลว่าแย่
    """
    rows = admet.merge_rows(
        [mol("A"), admet.sorafenib()],
        {"A": swiss_row(**{"GI absorption": "Low"}),
         admet.SORAFENIB_ID: swiss_row(**{"GI absorption": "Low"})},
        {})
    text = admet.format_report(rows, admet.summarise(rows))
    assert "ธงที่ซอราเฟนิบเองก็ติด" in text
    assert "gi_low" in text


def test_the_report_warns_loudly_when_sorafenib_is_missing():
    rows = admet.merge_rows([mol("A")], {"A": swiss_row()}, {})
    text = admet.format_report(rows, admet.summarise(rows))
    assert "ไม่พบซอราเฟนิบ" in text


def test_references_are_excluded_from_the_library_percentages():
    """สารอ้างอิงต้องไม่ถูกนับรวมเป็นอนุพันธ์ที่เราสร้าง"""
    rows = admet.merge_rows(
        [mol("A"), admet.sorafenib()],
        {"A": swiss_row(**{"GI absorption": "Low"}),
         admet.SORAFENIB_ID: swiss_row(**{"GI absorption": "Low"})},
        {})
    s = admet.summarise(rows)
    assert s["n_derived"] == 1
    assert s["flags_all"]["gi_low"]["n_known"] == 1


# ---------------------------------------------------------------------------
# รายงานต้องพูดว่านี่ไม่ใช่เกณฑ์คัดออก
# ---------------------------------------------------------------------------

def test_the_report_states_these_are_flags_not_exclusion_criteria():
    rows = admet.merge_rows([mol("A")], {"A": swiss_row()}, {})
    text = admet.format_report(rows, admet.summarise(rows))
    assert "ไม่ใช่เกณฑ์คัดออก" in text


def test_the_report_lists_every_flag_the_module_defines():
    rows = admet.merge_rows([mol("A")], {"A": swiss_row()}, {})
    text = admet.format_report(rows, admet.summarise(rows))
    for name in admet.FLAG_NAMES:
        assert name in text, name


# ---------------------------------------------------------------------------
# การส่งงาน (ด้วย Fetch ปลอม)
# ---------------------------------------------------------------------------

class FakeFetch:
    """Fetch ปลอม เก็บคำขอทุกอันไว้ให้ตรวจ"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, data=None):
        self.calls.append((url, data))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_a_batch_submission_posts_the_body_then_downloads_the_csv():
    fetch = FakeFetch([swiss_page("42"),
                       swiss_csv(["A", "CCO", "High", "No", "No",
                                  "No", "No", "No", "No", "No",
                                  "0.55", "0", "0", "0", "0"])])
    rows = admet.submit_swissadme_batch([mol("A", "CCO")], fetch,
                                        sleep=lambda s: None)
    assert rows[0]["ligand_id"] == "A"
    assert fetch.calls[0][0] == admet.SWISSADME_URL
    assert fetch.calls[0][1]["smiles"] == "CCO A"
    assert "42" in fetch.calls[1][0]


def test_a_refusal_from_the_server_stops_the_batch_instead_of_saving_nothing():
    fetch = FakeFetch([swiss_page("42", alert="molecules are too large")])
    with pytest.raises(SetupError) as exc:
        admet.submit_swissadme_batch([mol("A")], fetch, sleep=lambda s: None)
    assert "too large" in str(exc.value)


def test_an_empty_csv_is_reported_not_silently_accepted():
    # โหลดซ้ำแล้วยังว่าง ต้องฟ้อง (4 ครั้งคือจำนวนครั้งที่ลองโหลดไฟล์)
    fetch = FakeFetch([swiss_page("42")] + [SWISS_HEADER + "\n"] * 6)
    with pytest.raises(SetupError) as exc:
        admet.submit_swissadme_batch([mol("A")], fetch, sleep=lambda s: None)
    assert "ว่าง" in str(exc.value)


def test_a_403_is_retried_because_it_means_wait_not_forbidden():
    """
    SwissADME ตอบ 403 เมื่อมีการคำนวณค้างอยู่

    เว็บเขียนไว้เองว่าให้รอชุดก่อนเสร็จก่อนส่งชุดใหม่ 403 จึงเป็นการ
    บอกให้รอ ไม่ใช่การห้ามถาวร ถ้าเลิกทันทีจะเสียงานทั้งชุดเพราะจังหวะ
    """
    err = urllib.error.HTTPError("u", 403, "Forbidden", {}, None)
    fetch = FakeFetch([err, err, "ok"])
    slept = []
    got = admet.fetch_with_retry(fetch, "u", None, sleep=slept.append)
    assert got == "ok"
    assert len(slept) == 2
    assert slept[1] > slept[0]           # ถอยห่างขึ้นเรื่อย ๆ


def test_a_404_is_not_retried():
    err = urllib.error.HTTPError("u", 404, "Not Found", {}, None)
    fetch = FakeFetch([err])
    with pytest.raises(urllib.error.HTTPError):
        admet.fetch_with_retry(fetch, "u", None, sleep=lambda s: None)


def test_giving_up_says_how_many_tries_it_made():
    err = urllib.error.HTTPError("u", 503, "busy", {}, None)
    fetch = FakeFetch([err] * 4)
    with pytest.raises(SetupError) as exc:
        admet.fetch_with_retry(fetch, "u", None, tries=4, sleep=lambda s: None)
    assert "4" in str(exc.value)


# ---------------------------------------------------------------------------
# 🔴 แคช — ต้องไม่ส่งซ้ำไปรบกวนเซิร์ฟเวอร์เขา
# ---------------------------------------------------------------------------

def test_molecules_already_in_the_cache_are_not_sent_again(tmp_path):
    cache = tmp_path / "swiss.json"
    cache.write_text(json.dumps({"A": swiss_row()}), encoding="utf-8")
    fetch = FakeFetch([swiss_page("1"),
                       swiss_csv(["B", "CCC", "High", "No", "No",
                                  "No", "No", "No", "No", "No",
                                  "0.55", "0", "0", "0", "0"])])
    admet.run_swissadme([mol("A"), mol("B", "CCC")], cache, fetch,
                        delay=0, sleep=lambda s: None, log=lambda m: None)
    assert fetch.calls[0][1]["smiles"] == "CCC B"      # ไม่มี A
    assert set(json.loads(cache.read_text(encoding="utf-8"))) == {"A", "B"}


def test_the_cache_is_written_after_every_batch_not_at_the_end(tmp_path):
    """
    ถ้าเน็ตหลุดกลางทาง งานที่ส่งไปแล้วต้องไม่หาย

    ไม่ใช่เพื่อความสะดวกของเรา แต่เพราะงานที่หายคือการต้องกลับไป
    ขอให้เซิร์ฟเวอร์ของมหาวิทยาลัยคำนวณสิ่งเดิมซ้ำอีกครั้ง
    """
    cache = tmp_path / "swiss.json"
    fetch = FakeFetch([
        swiss_page("1"),
        swiss_csv(["A", "CCO", "High", "No", "No", "No", "No", "No", "No",
                   "No", "0.55", "0", "0", "0", "0"]),
        urllib.error.HTTPError("u", 500, "boom", {}, None),
        urllib.error.HTTPError("u", 500, "boom", {}, None),
        urllib.error.HTTPError("u", 500, "boom", {}, None),
        urllib.error.HTTPError("u", 500, "boom", {}, None),
    ])
    with pytest.raises(SetupError):
        admet.run_swissadme([mol("A"), mol("B")], cache, fetch, delay=0,
                            batch_size=1, sleep=lambda s: None,
                            log=lambda m: None)
    assert list(json.loads(cache.read_text(encoding="utf-8"))) == ["A"]


def test_a_corrupt_cache_file_reads_as_empty_instead_of_crashing(tmp_path):
    cache = tmp_path / "swiss.json"
    cache.write_text("{not json", encoding="utf-8")
    assert admet._load_cache(cache) == {}


def test_protox_sends_the_molblock_and_asks_for_the_models(monkeypatch):
    monkeypatch.setattr(admet, "protox_molblock", lambda smi: "MOLBLOCK")
    models = json.dumps({"dili": {"Prediction": "1", "Probability": "0.8"}})
    fetch = FakeFetch([PROTOX_PAGE, models])
    rec = admet.submit_protox_one(mol("A"), fetch, sleep=lambda s: None)
    assert rec["ld50_mg_per_kg"] == "800"
    assert rec["models"]["dili"]["prediction"] == "Active"
    assert fetch.calls[0][1]["smilesString"] == "MOLBLOCK"
    assert fetch.calls[1][1]["id"] == "17967766032275"


def test_protox_without_an_ld50_is_an_error_not_a_blank_row(monkeypatch):
    monkeypatch.setattr(admet, "protox_molblock", lambda smi: "MOLBLOCK")
    fetch = FakeFetch(["<html>server busy</html>"])
    with pytest.raises(SetupError):
        admet.submit_protox_one(mol("A"), fetch, sleep=lambda s: None)


# ---------------------------------------------------------------------------
# ไฟล์สำหรับวางด้วยมือ
# ---------------------------------------------------------------------------

def test_the_paste_files_use_crlf_so_the_web_form_sees_separate_lines(tmp_path):
    admet.write_paste_files([mol("A", "CCO"), mol("B", "CCC")], tmp_path)
    raw = (tmp_path / "swissadme_ชุดที่_01.txt").read_bytes()
    assert b"\r\n" in raw


def test_the_paste_files_are_split_at_the_limit_the_site_states(tmp_path):
    written = admet.write_paste_files([mol("m%d" % i) for i in range(201)],
                                      tmp_path)
    names = [p.name for p in written]
    assert "swissadme_ชุดที่_01.txt" in names
    assert "swissadme_ชุดที่_02.txt" in names


def test_the_protox_list_holds_only_the_selected_molecules(tmp_path):
    admet.write_paste_files(
        [mol("A", selected=True), mol("B", selected=False)], tmp_path)
    text = (tmp_path / "protox_รายการ.txt").read_text(encoding="utf-8")
    assert "A" in text
    assert "B\t" not in text


# ---------------------------------------------------------------------------
# การอ่านคลังโมเลกุล
# ---------------------------------------------------------------------------

def write_library(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ligand_id", "smiles",
                                           "inchikey", "passed"])
        w.writeheader()
        w.writerows(rows)


def test_molecules_that_did_not_pass_filtering_are_left_out(tmp_path):
    path = tmp_path / "lib.csv"
    write_library(path, [
        {"ligand_id": "A", "smiles": "CCO", "inchikey": "K1", "passed": "True"},
        {"ligand_id": "B", "smiles": "CCC", "inchikey": "K2", "passed": "False"},
    ])
    got = admet.read_library(path)
    assert [m.ligand_id for m in got] == ["A"]


def test_a_missing_library_says_which_command_to_run(tmp_path):
    with pytest.raises(SetupError) as exc:
        admet.read_library(tmp_path / "nope.csv")
    assert "filter" in str(exc.value)


def test_the_selected_set_is_matched_by_inchikey_not_by_row_order(tmp_path):
    """
    ตารางอันดับใช้ molecule_id (เลขในฐานข้อมูล) ไม่ใช่ ligand_id

    ถ้าจับคู่ด้วยลำดับแถวหรือเลข id ตรง ๆ กลุ่ม 177 ตัวจะเลื่อนไปคนละตัว
    โดยที่ไม่มีอะไรฟ้อง — ธงเตือนก็จะไปติดโมเลกุลที่ไม่เกี่ยวกัน
    """
    lib = tmp_path / "lib.csv"
    write_library(lib, [
        {"ligand_id": "A", "smiles": "CCO", "inchikey": "K1", "passed": "True"},
        {"ligand_id": "B", "smiles": "CCC", "inchikey": "K2", "passed": "True"},
    ])
    rank = tmp_path / "rank.csv"
    with open(rank, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["molecule_id", "inchikey", "passes"])
        w.writeheader()
        w.writerow({"molecule_id": "999", "inchikey": "K2", "passes": "1"})
        w.writerow({"molecule_id": "998", "inchikey": "K1", "passes": "0"})
    got = admet.mark_selected(admet.read_library(lib), lib, rank)
    assert {m.ligand_id: m.selected for m in got} == {"A": False, "B": True}


def test_without_a_ranking_file_nothing_is_marked_selected(tmp_path):
    lib = tmp_path / "lib.csv"
    write_library(lib, [
        {"ligand_id": "A", "smiles": "CCO", "inchikey": "K1", "passed": "True"}])
    got = admet.mark_selected(admet.read_library(lib), lib,
                              tmp_path / "missing.csv")
    assert got[0].selected is False


def test_a_named_reference_file_that_does_not_exist_is_an_error(tmp_path):
    with pytest.raises(SetupError):
        admet.read_references([tmp_path / "nope.csv"])


# ---------------------------------------------------------------------------
# 🔴 ไม่ส่งข้อมูลส่วนตัวออกไปนอกเครื่อง
# ---------------------------------------------------------------------------

def test_the_user_agent_carries_no_personal_information():
    """
    User-Agent ถูกส่งออกไปนอกเครื่องทุกคำขอ

    เซิร์ฟเวอร์วิชาการควรรู้ว่าใครเรียก จึงใส่ชื่อโครงงานกับที่อยู่ repo
    แต่ต้องไม่มีอีเมลหรือชื่อคน เพราะนั่นคือข้อมูลส่วนตัวที่รั่วไปทุกคำขอ
    """
    import inspect
    source = inspect.getsource(admet.http_fetch)
    assert "ysc-sorafenib" in source
    assert "@" not in source.split("headers=")[1].split("}")[0].replace(
        "(+https://github.com", "")
    assert "gmail" not in source.lower()


# ---------------------------------------------------------------------------
# ทางมือ — ต้องมีคำสั่งอ่านไฟล์ที่ดาวน์โหลดมาเข้าระบบ
# ---------------------------------------------------------------------------

def test_manual_csv_files_land_in_the_same_cache(tmp_path):
    """
    ถ้าทำด้วยมือแล้วไม่มีคำสั่งอ่านเข้าระบบ ผลจะค้างอยู่ในโฟลเดอร์

    แล้ว --report จะบอกว่ายังไม่มีผล ทั้งที่นั่งวางในเว็บไป 17 รอบแล้ว
    """
    manual = tmp_path / "manual"
    manual.mkdir()
    (manual / "swissadme_01.csv").write_text(
        swiss_csv(["A", "CCO", "Low", "No", "No", "No", "No", "No", "No",
                   "No", "0.55", "0", "0", "0", "0"]), encoding="utf-8")
    (manual / "swissadme_02.csv").write_text(
        swiss_csv(["B", "CCC", "High", "No", "No", "No", "No", "No", "No",
                   "No", "0.55", "0", "0", "0", "0"]), encoding="utf-8")
    cache_path = tmp_path / "swiss.json"
    cache = admet.import_manual_swissadme(manual, cache_path,
                                          log=lambda m: None)
    assert set(cache) == {"A", "B"}
    assert json.loads(cache_path.read_text(encoding="utf-8"))["A"][
        "GI absorption"] == "Low"


def test_manual_import_merges_with_what_was_already_fetched(tmp_path):
    cache_path = tmp_path / "swiss.json"
    cache_path.write_text(json.dumps({"Z": swiss_row()}), encoding="utf-8")
    manual = tmp_path / "manual"
    manual.mkdir()
    (manual / "s.csv").write_text(
        swiss_csv(["A", "CCO", "High", "No", "No", "No", "No", "No", "No",
                   "No", "0.55", "0", "0", "0", "0"]), encoding="utf-8")
    cache = admet.import_manual_swissadme(manual, cache_path,
                                          log=lambda m: None)
    assert set(cache) == {"A", "Z"}


def test_rows_the_website_auto_named_are_reported_and_not_imported(tmp_path):
    """
    ถ้าวาง SMILES ลงเว็บโดยไม่ติดชื่อไปด้วย เว็บจะตั้งชื่อให้เป็น
    "Molecule 1", "Molecule 2" ... ซึ่งจับคู่กับโมเลกุลของเราไม่ได้เลย

    ต้องฟ้อง ไม่ใช่รับเข้าแคชแล้วปล่อยให้ธงไปติดผิดตัว
    """
    manual = tmp_path / "manual"
    manual.mkdir()
    (manual / "s.csv").write_text(
        swiss_csv(["Molecule 1", "CCO", "Low", "No", "No", "No", "No", "No",
                   "No", "No", "0.55", "0", "0", "0", "0"]), encoding="utf-8")
    messages = []
    cache = admet.import_manual_swissadme(manual, cache_path=tmp_path / "c.json",
                                          log=messages.append)
    assert cache == {}
    assert any("Molecule" in m for m in messages)


def test_an_empty_manual_folder_says_so(tmp_path):
    manual = tmp_path / "manual"
    manual.mkdir()
    with pytest.raises(SetupError) as exc:
        admet.import_manual_swissadme(manual, tmp_path / "c.json",
                                      log=lambda m: None)
    assert "csv" in str(exc.value).lower()


def test_a_missing_manual_folder_says_what_to_do(tmp_path):
    with pytest.raises(SetupError) as exc:
        admet.import_manual_swissadme(tmp_path / "nope", tmp_path / "c.json",
                                      log=lambda m: None)
    assert "swissadme.csv" in str(exc.value)


def test_the_report_names_the_models_it_fetched_but_did_not_flag(tmp_path):
    """
    ขอ ProTox มา 9 โมเดล แต่ทำเป็นธงแค่ 3

    อีก 6 ตัวอยู่ในตารางครบ รายงานต้องบอกว่ามีอยู่ ไม่ใช่เงียบ
    ไม่งั้นจะดูเหมือนเราขอมาแค่ 3 ตัว
    """
    rows = admet.merge_rows([mol("A")], {"A": swiss_row()}, {})
    text = admet.format_report(rows, admet.summarise(rows))
    for name in ("neuro", "nephro", "respi", "cardio", "immuno", "cyto"):
        assert name in text, name


# ---------------------------------------------------------------------------
# 🔴 โมเลกุลที่ส่งไปแล้วไม่ได้ผลกลับ
# ---------------------------------------------------------------------------

def test_molecules_sent_but_not_returned_are_recorded_so_they_are_not_resent(tmp_path):
    """
    ถ้า SwissADME ไม่คืนผลของบางตัว (อ่าน SMILES ไม่ได้ ฯลฯ)

    การปล่อยให้ค้างเป็น "ยังไม่มีผล" หมายความว่าการรันซ้ำครั้งหน้าจะส่งไปอีก
    แล้วก็ไม่ได้กลับอีก วนอย่างนี้ตลอดไป = รบกวนเซิร์ฟเวอร์เขาฟรี ๆ ทุกครั้ง
    """
    cache = tmp_path / "swiss.json"
    only_a = swiss_csv(["A", "CCO", "High", "No", "No", "No", "No", "No",
                        "No", "No", "0.55", "0", "0", "0", "0"])  # ไม่มี B
    # โหลดไฟล์ซ้ำครบทุกครั้งแล้ว B ก็ยังไม่มา จึงเป็นความล้มเหลวจริง
    fetch = FakeFetch([swiss_page("1")] + [only_a] * 6)
    admet.run_swissadme([mol("A"), mol("B")], cache, fetch, delay=0,
                        sleep=lambda s: None, log=lambda m: None)
    saved = json.loads(cache.read_text(encoding="utf-8"))
    assert set(saved) == {"A", "B"}
    assert "error" in saved["B"]

    # รันซ้ำแล้วต้องไม่ส่งอะไรเลย
    fetch2 = FakeFetch([])
    admet.run_swissadme([mol("A"), mol("B")], cache, fetch2, delay=0,
                        sleep=lambda s: None, log=lambda m: None)
    assert fetch2.calls == []


def test_a_recorded_failure_reads_as_no_data_not_as_no_flags():
    """
    "ส่งแล้วไม่ได้กลับ" ต้องไม่ถูกนับเป็น "ส่งแล้วทุกธงไม่ติด"

    ไม่งั้นโมเลกุลที่คำนวณไม่สำเร็จจะทำให้สัดส่วนที่ติดธงดูต่ำกว่าความจริง
    """
    rows = admet.merge_rows(
        [mol("A")], {"A": {"ligand_id": "A", "error": "ไม่คืนผล"}}, {})
    assert rows[0]["swissadme"] == 0
    assert rows[0]["flag_gi_low"] == ""
    s = admet.summarise(rows)
    assert s["flags_all"]["gi_low"]["n_known"] == 0


def test_one_molecule_protox_cannot_read_does_not_kill_the_whole_run(monkeypatch, tmp_path):
    monkeypatch.setattr(admet, "protox_molblock", lambda smi: "MOLBLOCK")
    models = json.dumps({"dili": {"Prediction": "0", "Probability": "0.9"}})
    fetch = FakeFetch(["<html>no ld50</html>",            # A พัง
                       PROTOX_PAGE, models])              # B ผ่าน
    cache = tmp_path / "protox.json"
    got = admet.run_protox([mol("A"), mol("B")], cache, fetch, delay=0,
                           sleep=lambda s: None, log=lambda m: None)
    assert "error" in got["A"]
    assert got["B"]["ld50_mg_per_kg"] == "800"


def test_many_failures_in_a_row_stop_the_run_because_that_is_the_server(monkeypatch, tmp_path):
    """
    พลาดตัวเดียว = โมเลกุลนั้นมีปัญหา · พลาดติดกันหลายตัว = เซิร์ฟเวอร์มีปัญหา

    ถ้าเดินต่อไปเรื่อย ๆ จะบันทึกว่าทั้ง 178 ตัวล้มเหลว แล้วจะไม่ลองใหม่อีกเลย
    """
    monkeypatch.setattr(admet, "protox_molblock", lambda smi: "MOLBLOCK")
    fetch = FakeFetch(["<html>down</html>"] * 10)
    with pytest.raises(SetupError) as exc:
        admet.run_protox([mol("m%d" % i) for i in range(10)],
                         tmp_path / "p.json", fetch, delay=0,
                         consecutive_limit=3, sleep=lambda s: None,
                         log=lambda m: None)
    assert "เซิร์ฟเวอร์" in str(exc.value)


def test_a_connection_that_times_out_is_retried_not_fatal():
    """
    ชุดละ 200 ตัวใช้เวลาหลายสิบนาที การเชื่อมต่อหลุดเป็นเรื่องปกติ

    socket timeout ไม่ได้ขึ้นเป็น URLError เสมอไป ถ้าไม่จับไว้
    งานทั้งก้อนจะตายเพราะชุดเดียวที่ช้า
    """
    fetch = FakeFetch([TimeoutError("timed out"), "ok"])
    got = admet.fetch_with_retry(fetch, "u", None, sleep=lambda s: None)
    assert got == "ok"


def test_the_timeout_is_long_enough_for_a_full_batch():
    """
    SwissADME คำนวณแบบค้างสายไว้ ไม่มีเลขงานให้มารับทีหลัง

    ถ้าตัวหมดเวลาสั้นกว่าเวลาที่เขาใช้คำนวณ สายจะหลุดตอนเขาทำไปครึ่งทาง
    งานที่เขาคำนวณไปทิ้งเปล่า แล้วเราต้องส่งไปรบกวนเขาซ้ำตั้งแต่ต้น
    """
    assert admet.HTTP_TIMEOUT >= 3600


# ---------------------------------------------------------------------------
# 🔴 สายหลุดกลางทางหลังเซิร์ฟเวอร์คำนวณเสร็จแล้ว
# ---------------------------------------------------------------------------

def test_a_truncated_response_is_retried_not_fatal():
    """
    IncompleteRead เป็น HTTPException ไม่ใช่ OSError

    ถ้าไม่จับไว้ งานทั้ง 17 ชุดจะตายเพราะสายหลุดครั้งเดียว ซึ่งเกิดได้
    ง่ายมากเพราะหน้าผลของชุดละ 200 ตัวใหญ่กว่า 1.5 MB
    """
    import http.client
    fetch = FakeFetch([http.client.IncompleteRead(b"partial"), "ok"])
    got = admet.fetch_with_retry(fetch, "u", None, sleep=lambda s: None)
    assert got == "ok"


def test_a_batch_bigger_than_the_site_allows_is_refused():
    """
    SwissADME FAQ: "Do NOT exceed 200 entries per list"

    ถ้าใครตั้ง --batch-size 500 เพื่อให้เร็วขึ้น ต้องฟ้อง ไม่ใช่ส่งไปแล้ว
    ให้เซิร์ฟเวอร์เขาปฏิเสธหรือคำนวณผิด
    """
    with pytest.raises(SetupError) as exc:
        admet.batches([mol("a")], admet.SWISSADME_BATCH + 1)
    assert "200" in str(exc.value)


def test_a_smaller_batch_size_is_allowed_for_flaky_connections():
    groups = admet.batches([mol("m%d" % i) for i in range(120)], 50)
    assert [len(g) for g in groups] == [50, 50, 20]


# ---------------------------------------------------------------------------
# 🔴 แถวที่หายเพราะเน็ต ไม่ใช่เพราะเคมี
# ---------------------------------------------------------------------------

def test_a_short_csv_is_downloaded_again_before_giving_up():
    """
    ชุดละ 50 ตัวเคยได้กลับมา 33 ตัว เพราะสายหลุดตอนโหลดไฟล์

    ไม่ใช่เพราะ SwissADME คำนวณ 17 ตัวนั้นไม่สำเร็จ ไฟล์นี้เป็นไฟล์นิ่ง
    บนเซิร์ฟเวอร์เขาแล้ว การโหลดซ้ำแทบไม่กินแรงเขา ต่างจากการส่งใหม่
    ซึ่งทำให้เขาต้องคำนวณทั้งชุดอีกรอบ
    """
    short = swiss_csv(["A", "CCO", "High", "No", "No", "No", "No", "No", "No",
                       "No", "0.55", "0", "0", "0", "0"])
    full = swiss_csv(["A", "CCO", "High", "No", "No", "No", "No", "No", "No",
                      "No", "0.55", "0", "0", "0", "0"],
                     ["B", "CCC", "Low", "No", "No", "No", "No", "No", "No",
                      "No", "0.55", "0", "0", "0", "0"])
    fetch = FakeFetch([short, full])
    rows = admet.download_swissadme_csv("1", expected=2, fetch=fetch,
                                        sleep=lambda s: None)
    assert [r["ligand_id"] for r in rows] == ["A", "B"]
    assert len(fetch.calls) == 2


def test_a_complete_csv_is_not_downloaded_twice():
    full = swiss_csv(["A", "CCO", "High", "No", "No", "No", "No", "No", "No",
                      "No", "0.55", "0", "0", "0", "0"])
    fetch = FakeFetch([full])
    admet.download_swissadme_csv("1", expected=1, fetch=fetch,
                                 sleep=lambda s: None)
    assert len(fetch.calls) == 1


def test_the_best_attempt_is_kept_when_none_is_complete():
    """ได้ไม่ครบทุกครั้ง ก็ต้องเก็บครั้งที่ได้มากที่สุด ไม่ใช่ครั้งสุดท้าย"""
    one = swiss_csv(["A", "CCO", "High", "No", "No", "No", "No", "No", "No",
                     "No", "0.55", "0", "0", "0", "0"])
    two = swiss_csv(["A", "CCO", "High", "No", "No", "No", "No", "No", "No",
                     "No", "0.55", "0", "0", "0", "0"],
                    ["B", "CCC", "Low", "No", "No", "No", "No", "No", "No",
                     "No", "0.55", "0", "0", "0", "0"])
    fetch = FakeFetch([one, two, one, one])
    rows = admet.download_swissadme_csv("1", expected=3, fetch=fetch,
                                        tries=4, sleep=lambda s: None)
    assert len(rows) == 2


def test_retry_failed_sends_the_recorded_failures_again(tmp_path):
    """
    โมเลกุลที่บันทึกว่าล้มเหลวต้องมีทางส่งใหม่

    ไม่งั้นความล้มเหลวที่เกิดจากเน็ตจะกลายเป็นความล้มเหลวถาวร
    แล้วรายงานจะบอกว่าโมเลกุลพวกนั้น "คำนวณไม่สำเร็จ" ซึ่งไม่จริง
    """
    cache = tmp_path / "swiss.json"
    cache.write_text(json.dumps({
        "A": swiss_row(),
        "B": {"ligand_id": "B", "error": "SwissADME ไม่คืนผลของโมเลกุลนี้"},
    }), encoding="utf-8")
    fetch = FakeFetch([swiss_page("1"),
                       swiss_csv(["B", "CCC", "Low", "No", "No", "No", "No",
                                  "No", "No", "No", "0.55", "0", "0", "0", "0"])])
    admet.run_swissadme([mol("A"), mol("B", "CCC")], cache, fetch, delay=0,
                        retry_failed=True, sleep=lambda s: None,
                        log=lambda m: None)
    saved = json.loads(cache.read_text(encoding="utf-8"))
    assert saved["B"]["GI absorption"] == "Low"
    assert "error" not in saved["B"]
    assert fetch.calls[0][1]["smiles"] == "CCC B"      # ส่งแค่ B ไม่ส่ง A


def test_without_the_flag_recorded_failures_are_left_alone(tmp_path):
    cache = tmp_path / "swiss.json"
    cache.write_text(json.dumps({
        "B": {"ligand_id": "B", "error": "ไม่คืนผล"}}), encoding="utf-8")
    fetch = FakeFetch([])
    admet.run_swissadme([mol("B")], cache, fetch, delay=0,
                        sleep=lambda s: None, log=lambda m: None)
    assert fetch.calls == []


# ---------------------------------------------------------------------------
# 🔴 ตัวเทียบต้องมาก่อน ไม่ใช่มาท้ายสุด
# ---------------------------------------------------------------------------

class FakeArgs:
    def __init__(self, library, ranking):
        self.library = str(library)
        self.ranking = str(ranking)
        self.references = []


def test_sorafenib_is_submitted_first_not_last(tmp_path):
    """
    ถ้าซอราเฟนิบอยู่ชุดที่ 67 ของ 67 แล้วงานตายกลางทาง

    เราจะมีผลของอนุพันธ์เป็นพัน ๆ ตัวแต่ไม่มีตัวเทียบเลยสักตัว
    แล้วตัวเลขทั้งหมดจะตีความไม่ได้ว่าแย่กว่ายาที่ใช้จริงหรือไม่
    """
    lib = tmp_path / "lib.csv"
    write_library(lib, [
        {"ligand_id": "A", "smiles": "CCO", "inchikey": "K1", "passed": "True"},
        {"ligand_id": "B", "smiles": "CCC", "inchikey": "K2", "passed": "True"},
    ])
    got = admet.collect_molecules(FakeArgs(lib, tmp_path / "none.csv"))
    assert got[0].ligand_id == admet.SORAFENIB_ID
    assert [m.ligand_id for m in got[1:]] == ["A", "B"]


def test_the_report_explains_why_the_protox_columns_are_equal():
    """
    ProTox ส่งไปเฉพาะกลุ่มที่เลือก สองคอลัมน์ของธง ProTox จึงเท่ากัน

    คนอ่านอาจเข้าใจว่าทั้งคลังมีแค่ 177 ตัว รายงานต้องบอกเอง
    """
    rows = admet.merge_rows([mol("A", selected=True)], {},
                            {"A": {"tox_class": "4"}})
    text = admet.format_report(rows, admet.summarise(rows))
    assert "สองคอลัมน์แรกของสี่ธงนั้นจึงเท่ากัน" in text


def test_the_wait_between_csv_attempts_is_long_enough_to_matter():
    """
    เคยได้ 6 แถวจาก 50 เพราะเซิร์ฟเวอร์ยังเขียนไฟล์ไม่เสร็จ

    ถ้าหน้าผลถูกตัดกลางทาง เราได้เลขโฟลเดอร์มาตั้งแต่ตอนที่เขายังคำนวณไม่จบ
    การลองซ้ำถี่ ๆ ไม่ช่วยเลย เพราะเขายังทำไม่เสร็จอยู่ดี
    """
    import inspect
    sig = inspect.signature(admet.download_swissadme_csv)
    assert sig.parameters["pause"].default >= 60
    assert sig.parameters["tries"].default >= 6


# ---------------------------------------------------------------------------
# 🔴 หยุดเองตามจำนวนชุด — เพราะระบบที่รันมีเพดานเวลา
#    ถูกตัดกลางชุดแล้วผลชุดนั้นหายเปล่า ๆ
# ---------------------------------------------------------------------------

def test_the_run_stops_itself_after_the_batch_limit(tmp_path):
    cache = tmp_path / "swiss.json"
    fetch = FakeFetch([swiss_page("1"),
                       swiss_csv(["A", "CC", "Low", "No", "No", "No", "No",
                                  "No", "No", "No", "0.55",
                                  "0", "0", "0", "0"])])
    saved = admet.run_swissadme([mol("A"), mol("B", "CCC")], cache, fetch,
                                delay=0, batch_size=1, max_batches=1,
                                sleep=lambda s: None, log=lambda m: None)
    # ชุดที่ 2 ต้องไม่ถูกส่งเลย — ไม่ใช่ส่งแล้วบันทึกว่าล้มเหลว
    assert len(fetch.calls) == 2                 # ส่งฟอร์ม + โหลด csv ของชุดแรก
    assert "A" in saved and "B" not in saved


def test_the_batch_limit_is_off_by_default(tmp_path):
    cache = tmp_path / "swiss.json"
    fetch = FakeFetch([
        swiss_page("1"),
        swiss_csv(["A", "CC", "Low", "No", "No", "No", "No", "No", "No", "No",
                   "0.55", "0", "0", "0", "0"]),
        swiss_page("2"),
        swiss_csv(["B", "CCC", "High", "No", "No", "No", "No", "No", "No",
                   "No", "0.55", "0", "0", "0", "0"]),
    ])
    saved = admet.run_swissadme([mol("A"), mol("B", "CCC")], cache, fetch,
                                delay=0, batch_size=1,
                                sleep=lambda s: None, log=lambda m: None)
    assert "A" in saved and "B" in saved


# ---------------------------------------------------------------------------
# 🔴 ไฟล์ผลว่างชุดเดียว = เว็บไม่ว่าง ไม่ใช่เหตุให้ทิ้งงานทั้งก้อน
#    แต่ว่างติดกันหลายชุด = ปัญหาอยู่ที่เรา ต้องหยุด
# ---------------------------------------------------------------------------

def _empty_then_good():
    """ชุดแรกได้ไฟล์ว่าง (รอครบทุกรอบ) ชุดที่สองได้ผลปกติ"""
    replies = [swiss_page("1")] + [""] * 6
    replies += [swiss_page("2"),
                swiss_csv(["B", "CCC", "High", "No", "No", "No", "No", "No",
                           "No", "No", "0.55", "0", "0", "0", "0"])]
    return FakeFetch(replies)


def test_one_empty_result_file_skips_that_batch_and_carries_on(tmp_path):
    cache = tmp_path / "swiss.json"
    saved = admet.run_swissadme([mol("A"), mol("B", "CCC")], cache,
                                _empty_then_good(), delay=0, batch_size=1,
                                sleep=lambda s: None, log=lambda m: None)
    assert "error" in saved["A"]          # ชุดที่ว่างถูกบันทึกไว้ให้ส่งใหม่ภายหลัง
    assert saved["B"]["GI absorption"] == "High"   # ชุดถัดไปยังได้ทำ


def test_empty_result_files_in_a_row_stop_the_run(tmp_path):
    cache = tmp_path / "swiss.json"
    fetch = FakeFetch([swiss_page(str(n // 7 + 1)) if n % 7 == 0 else ""
                       for n in range(7 * 3)])
    with pytest.raises(admet.SetupError) as got:
        admet.run_swissadme([mol("A"), mol("B"), mol("C"), mol("D")], cache,
                            fetch, delay=0, batch_size=1, empty_limit=3,
                            sleep=lambda s: None, log=lambda m: None)
    assert "ติดกัน" in str(got.value)
    # ชุดที่ 4 ต้องไม่ถูกส่ง — หยุดแล้วคือหยุด
    saved = json.loads(cache.read_text(encoding="utf-8"))
    assert "D" not in saved
