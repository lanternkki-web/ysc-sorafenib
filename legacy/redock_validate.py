#!/usr/bin/env python
"""
redock_validate.py — ตรวจสอบความถูกต้องของวิธี docking ด้วยการ redock

หลักการ: เอาลิแกนด์ที่ตกผลึกร่วมออกจากโปรตีน แล้วให้ Vina หาตำแหน่งเดิมให้เจอ
ถ้าหาเจอ (RMSD < 2.00 A) แปลว่าวิธีที่ตั้งไว้ทำนายตำแหน่งการจับได้ถูกต้อง

นี่คือด่านที่ต้องผ่านก่อน docking ชุดใหญ่ทั้งหมด
ถ้าไม่ผ่าน คะแนนที่ได้จากไปป์ไลน์จะไม่มีความหมาย

ขั้นตอนที่สคริปต์ทำให้:
  1. อ่านลิแกนด์อ้างอิงจาก refs/<name>_ligand.sdf
  2. เติมไฮโดรเจน สร้างโครงสร้าง 3 มิติใหม่ แล้วแปลงเป็น PDBQT
     (สร้างใหม่ทั้งหมด ไม่ใช้พิกัดเดิม ไม่งั้นจะเป็นการโกง)
  3. dock เข้าไปในตัวรับด้วยพารามิเตอร์จาก config.yaml
  4. วัด RMSD ของทุกท่าที่ได้เทียบกับผลึก โดยแก้ความสมมาตรด้วย sPyRMSD

ใช้:
    python redock_validate.py --receptor vegfr2_4asd
    python redock_validate.py --receptor vegfr2_4asd --from-crystal   # ทดสอบขีดบน
"""

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import yaml
except ImportError:
    sys.exit("ต้องติดตั้งก่อน:  pip install pyyaml")

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

THRESHOLD = 2.00  # A — เกณฑ์มาตรฐานของวงการ


def ligand_to_pdbqt(mol, out_path):
    """RDKit mol -> PDBQT ด้วย Meeko"""
    from meeko import MoleculePreparation
    setups = MoleculePreparation().prepare(mol)
    try:
        from meeko import PDBQTWriterLegacy
        for s in setups:
            txt, ok, err = PDBQTWriterLegacy.write_string(s)
            if ok:
                Path(out_path).write_text(txt, encoding="utf-8")
                return True, None
        return False, f"Meeko: {err}"
    except ImportError:
        Path(out_path).write_text(MoleculePreparation().write_pdbqt_string(),
                                  encoding="utf-8")
        return True, None


def rmsd_symmetry_corrected(ref_mol, probe_mol):
    """RMSD ที่แก้ความสมมาตรของโมเลกุลแล้ว

    จำเป็นมาก: วงแหวนที่พลิกได้และหมู่ที่เหมือนกันทำให้ RMSD แบบธรรมดา
    สูงเกินจริง แล้วจะสรุปผิดว่าไม่ผ่านทั้งที่จริงผ่าน
    """
    from spyrmsd import rmsd as srmsd
    from spyrmsd.molecule import Molecule

    r = Molecule.from_rdkit(ref_mol)
    p = Molecule.from_rdkit(probe_mol)
    r.strip()   # เอาไฮโดรเจนออก เทียบเฉพาะอะตอมหนักตามมาตรฐาน
    p.strip()

    return srmsd.symmrmsd(
        r.coordinates, p.coordinates,
        r.atomicnums, p.atomicnums,
        r.adjacency_matrix, p.adjacency_matrix,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--receptor", required=True, help="ชื่อ receptor ตามใน config.yaml")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ref", default=None, help="ไฟล์ลิแกนด์อ้างอิง (.sdf)")
    ap.add_argument("--from-crystal", action="store_true",
                    help="ใช้พิกัดจากผลึกเป็นจุดตั้งต้น (ทดสอบขีดบนของวิธี)")
    ap.add_argument("--exhaustiveness", type=int, default=None,
                    help="override ค่าใน config (ใช้ตอนไล่แก้ปัญหา)")
    ap.add_argument("--outdir", default="results/redock")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.receptor not in cfg["receptors"]:
        sys.exit(f"ไม่มี '{args.receptor}' ใน config\n"
                 f"ที่มี: {sorted(cfg['receptors'])}")
    rec = cfg["receptors"][args.receptor]
    d = cfg["docking"]
    exh = args.exhaustiveness or d["exhaustiveness"]

    ref_path = Path(args.ref or f"refs/{args.receptor}_ligand.sdf")
    rec_path = Path(rec["pdbqt"])
    for p, what in [(ref_path, "ลิแกนด์อ้างอิง"), (rec_path, "ตัวรับ PDBQT")]:
        if not p.exists():
            sys.exit(f"ไม่พบ{what}: {p}")

    if all(abs(c) < 1e-9 for c in rec["center"]):
        sys.exit(f"center ของ {args.receptor} ยังเป็น [0,0,0] — รัน make_box.py ก่อน")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print(f"REDOCKING VALIDATION — {args.receptor}")
    print("=" * 62)
    print(f"ตัวรับ        : {rec_path}")
    print(f"ลิแกนด์อ้างอิง : {ref_path}")
    print(f"box center    : {rec['center']}")
    print(f"box size      : {rec['size']}")
    print(f"exhaustiveness: {exh}  |  seed: {d['seed']}")
    print(f"โหมด          : {'จากพิกัดผลึก (ขีดบน)' if args.from_crystal else 'สร้าง 3 มิติใหม่ (ของจริง)'}")
    print()

    # ---------- อ่านลิแกนด์อ้างอิง ----------
    ref_mol = next(iter(Chem.SDMolSupplier(str(ref_path), removeHs=False)), None)
    if ref_mol is None:
        sys.exit(f"อ่าน {ref_path} ไม่ได้")
    n_heavy = ref_mol.GetNumHeavyAtoms()
    print(f"ลิแกนด์อ้างอิง: {n_heavy} อะตอมหนัก")

    # ---------- เตรียมลิแกนด์สำหรับ dock ----------
    if args.from_crystal:
        # ใช้พิกัดเดิม — บอกขีดบนว่าวิธีนี้ดีที่สุดได้แค่ไหน
        probe = Chem.AddHs(ref_mol, addCoords=True)
    else:
        # สร้างโครงสร้าง 3 มิติใหม่จากศูนย์ — นี่คือการทดสอบที่แท้จริง
        smi = Chem.MolToSmiles(Chem.RemoveHs(ref_mol))
        probe = Chem.AddHs(Chem.MolFromSmiles(smi))
        p = AllChem.ETKDGv3()
        p.randomSeed = d["seed"]
        if AllChem.EmbedMolecule(probe, p) < 0:
            sys.exit("สร้างโครงสร้าง 3 มิติไม่สำเร็จ")
        if AllChem.MMFFHasAllMoleculeParams(probe):
            AllChem.MMFFOptimizeMolecule(probe, maxIters=1000)
        else:
            AllChem.UFFOptimizeMolecule(probe, maxIters=1000)
        print(f"สร้างโครงสร้างใหม่จาก SMILES: {smi}")

    tmp = Path(tempfile.mkdtemp())
    lig_pdbqt = tmp / "probe.pdbqt"
    ok, err = ligand_to_pdbqt(probe, lig_pdbqt)
    if not ok:
        sys.exit(f"แปลงลิแกนด์เป็น PDBQT ไม่สำเร็จ: {err}")

    # ---------- dock ----------
    pose_path = out / f"{args.receptor}_redock.pdbqt"
    cx, cy, cz = rec["center"]
    sx, sy, sz = rec["size"]
    cmd = [
        cfg["run"]["vina_exe"],
        "--receptor", str(rec_path), "--ligand", str(lig_pdbqt),
        "--out", str(pose_path),
        "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
        "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
        "--exhaustiveness", str(exh),
        "--num_modes", str(d["num_modes"]),
        "--seed", str(d["seed"]),
        "--cpu", "4",
    ]
    print("\nกำลัง dock... (อาจใช้เวลาสักครู่)")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if not pose_path.exists():
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
        sys.exit("Vina ไม่ได้สร้างไฟล์ท่าการจับ")

    # ---------- วัด RMSD ทุกท่า ----------
    from meeko import PDBQTMolecule, RDKitMolCreate
    pm = PDBQTMolecule.from_file(str(pose_path), skip_typing=True)
    poses = RDKitMolCreate.from_pdbqt_mol(pm)
    poses = [m for m in poses if m is not None]
    if not poses:
        sys.exit("อ่านท่าการจับจากผลลัพธ์ไม่ได้")

    multi = poses[0]
    n_conf = multi.GetNumConformers()

    affinities = []
    for line in (pose_path.read_text(encoding="utf-8")).splitlines():
        if line.startswith("REMARK VINA RESULT:"):
            affinities.append(float(line.split(":")[1].split()[0]))

    ref_noh = Chem.RemoveHs(ref_mol)
    rows = []
    print(f"\n{'ท่า':>4}  {'คะแนน':>10}  {'RMSD (A)':>10}   ผล")
    print("-" * 46)
    for i in range(n_conf):
        pose = Chem.Mol(multi, confId=i) if n_conf > 1 else multi
        single = Chem.Mol(multi)
        single.RemoveAllConformers()
        single.AddConformer(multi.GetConformer(i), assignId=True)
        try:
            r = rmsd_symmetry_corrected(ref_noh, Chem.RemoveHs(single))
        except Exception as e:
            print(f"  {i+1:>2}  คำนวณ RMSD ไม่ได้: {e}")
            continue
        aff = affinities[i] if i < len(affinities) else float("nan")
        mark = "PASS" if r < THRESHOLD else "fail"
        star = " <-- ท่าที่ดีที่สุด" if i == 0 else ""
        print(f"  {i+1:>2}  {aff:>10.2f}  {r:>10.2f}   {mark}{star}")
        rows.append({"rank": i + 1, "affinity": aff, "rmsd": float(r)})

    if not rows:
        sys.exit("วัด RMSD ไม่สำเร็จเลยสักท่า")

    top = rows[0]
    best = min(rows, key=lambda x: x["rmsd"])

    print("\n" + "=" * 62)
    print(f"ท่าที่คะแนนดีที่สุด  : RMSD {top['rmsd']:.2f} A  (คะแนน {top['affinity']:.2f})")
    print(f"ท่าที่ RMSD ดีที่สุด : RMSD {best['rmsd']:.2f} A  (อันดับ {best['rank']})")
    print("=" * 62)

    if top["rmsd"] < THRESHOLD:
        print(f"\n✅ ผ่าน — ท่าอันดับ 1 มี RMSD < {THRESHOLD:.2f} A")
        print("   วิธี docking ทำนายตำแหน่งการจับได้ถูกต้อง เดินหน้าชุดใหญ่ได้")
    elif best["rmsd"] < THRESHOLD:
        print(f"\n⚠️  ผ่านบางส่วน — หาท่าที่ถูกต้องเจอ (อันดับ {best['rank']}) "
              f"แต่ไม่ได้จัดให้เป็นอันดับ 1")
        print("   ลองเพิ่ม --exhaustiveness 32 ดู")
        print("   ถ้ายังเหมือนเดิม ให้รายงานตามจริงว่าเป็นข้อจำกัดของ scoring function")
    else:
        print(f"\n❌ ไม่ผ่าน — RMSD ดีที่สุด {best['rmsd']:.2f} A เกิน {THRESHOLD:.2f} A")
        print("   สาเหตุที่พบบ่อย เรียงตามความน่าจะเป็น:")
        print("     1. docking box ผิดตำแหน่งหรือเล็กเกินไป")
        print("     2. ลบโคแฟกเตอร์ที่จำเป็นในช่องจับออกไป (ไอออนโลหะ)")
        print("     3. เตรียมตัวรับไม่ถูกต้อง (ไฮโดรเจน/ประจุ)")
        print("     4. ลิแกนด์อ้างอิงพันธะผิด -> RMSD ผิดตาม")
        print("\n   ลองรันด้วย --from-crystal เพื่อแยกสาเหตุ:")
        print("     ถ้า --from-crystal ผ่าน = ปัญหาอยู่ที่การค้นหา (เพิ่ม exhaustiveness)")
        print("     ถ้า --from-crystal ไม่ผ่านด้วย = ปัญหาอยู่ที่ box หรือการเตรียมไฟล์")

    report = {
        "receptor": args.receptor,
        "receptor_pdbqt": str(rec_path),
        "reference_ligand": str(ref_path),
        "n_heavy_atoms": n_heavy,
        "box_center": rec["center"], "box_size": rec["size"],
        "exhaustiveness": exh, "seed": d["seed"],
        "mode": "from_crystal" if args.from_crystal else "regenerated_3d",
        "threshold_A": THRESHOLD,
        "top_pose_rmsd": top["rmsd"], "top_pose_affinity": top["affinity"],
        "best_rmsd": best["rmsd"], "best_rmsd_rank": best["rank"],
        "passed": bool(top["rmsd"] < THRESHOLD),
        "all_poses": rows,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    rep_path = out / f"{args.receptor}_redock_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nบันทึกผลไว้ที่ {rep_path}")
    print("ไฟล์นี้คือหลักฐาน validation ที่ต้องแนบในรายงานและส่งผู้เชี่ยวชาญ")


if __name__ == "__main__":
    main()
