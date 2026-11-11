#!/usr/bin/env python
"""
check_env.py — ตรวจว่าติดตั้งครบและใช้งานได้จริง

รันซ้ำได้ทุกเมื่อ เช่น หลังลงอะไรเพิ่ม หรือตอนย้ายเครื่อง

    python check_env.py
"""

import importlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path

# (ชื่อที่ใช้ import, ชื่อที่คนเรียก, จำเป็นไหม, ใช้ตอนไหน)
PACKAGES = [
    ("rdkit",                     "RDKit",            True,  "แกนกลางทุกขั้นตอน"),
    ("numpy",                     "NumPy",            True,  "คำนวณ"),
    ("scipy",                     "SciPy",            True,  "Spearman, bootstrap"),
    ("pandas",                    "pandas",           True,  "จัดการตาราง"),
    ("yaml",                      "PyYAML",           True,  "อ่าน config.yaml"),
    ("sklearn",                   "scikit-learn",     True,  "surrogate model"),
    ("meeko",                     "Meeko",            True,  "สร้างไฟล์ PDBQT"),
    ("matplotlib",                "matplotlib",       True,  "รูปในรายงาน"),
    ("seaborn",                   "seaborn",          False, "รูปในรายงาน"),
    ("crem",                      "CReM",             True,  "สร้างอนุพันธ์ (ตอนที่ 1)"),
    ("dimorphite_dl",             "Dimorphite-DL",    True,  "protonation ที่ pH 7.4"),
    ("spyrmsd",                   "sPyRMSD",          True,  "RMSD แก้ความสมมาตร (redocking)"),
    ("chembl_webresource_client", "ChEMBL client",    True,  "ดึงข้อมูล ChEMBL"),
    ("pdb2pqr",                   "PDB2PQR",          False, "protonation โปรตีน (มีเว็บสำรอง)"),
    ("lightgbm",                  "LightGBM",         False, "surrogate (สัปดาห์ที่ 3)"),
    ("prolif",                    "ProLIF",           False, "วิเคราะห์พันธะ top-K"),
    ("statsmodels",               "statsmodels",      False, "ปรับค่า p หลายคู่"),
]

VINA_CANDIDATES = [
    r"C:\tools\vina\vina.exe",
    r"C:\Program Files\vina\vina.exe",
]


def check_packages():
    ok, missing_req, missing_opt = [], [], []
    print("แพ็กเกจ Python")
    print("-" * 68)
    for mod, name, required, purpose in PACKAGES:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "")
            print(f"  ✅ {name:<18} {ver:<12} {purpose}")
            ok.append((name, ver))
        except Exception as e:
            mark = "❌" if required else "⚪"
            reason = f"{type(e).__name__}"
            print(f"  {mark} {name:<18} {'':<12} {purpose}  [{reason}]")
            (missing_req if required else missing_opt).append(name)
    return ok, missing_req, missing_opt


def check_vina():
    print("\nAutoDock Vina")
    print("-" * 68)
    exe = next((p for p in VINA_CANDIDATES if Path(p).exists()), None) \
        or shutil.which("vina") or shutil.which("vina.exe")
    if not exe:
        print("  ❌ ไม่พบ vina.exe")
        print(f"     วางไฟล์ที่ {VINA_CANDIDATES[0]} แล้วรันใหม่")
        return None
    try:
        out = subprocess.run([exe, "--version"], capture_output=True,
                             text=True, timeout=30)
        line = (out.stdout or out.stderr).strip().splitlines()[0]
        print(f"  ✅ {line}")
        print(f"     ที่อยู่: {exe}")
        print(f"     ** จดบรรทัดนี้ลงเมธอด **")
        return exe
    except Exception as e:
        print(f"  ❌ เรียกใช้ไม่ได้: {e}")
        return None


def smoke_test():
    """ทดสอบจริง: SMILES -> 3D -> PDBQT (ขั้นตอนเดียวกับที่ใช้จริง)"""
    print("\nทดสอบการทำงานจริง (sorafenib -> PDBQT)")
    print("-" * 68)
    smiles = ("CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1")
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, Descriptors
        from meeko import MoleculePreparation

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print("  ❌ RDKit อ่าน SMILES ไม่ได้")
            return False
        print(f"  ✅ RDKit อ่าน SMILES ได้  (MW = {Descriptors.MolWt(mol):.1f})")

        mol = Chem.AddHs(mol)
        p = AllChem.ETKDGv3()
        p.randomSeed = 42
        if AllChem.EmbedMolecule(mol, p) < 0:
            print("  ❌ สร้างโครงสร้าง 3 มิติไม่สำเร็จ")
            return False
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        print("  ✅ สร้างและปรับโครงสร้าง 3 มิติได้")

        setups = MoleculePreparation().prepare(mol)
        try:
            from meeko import PDBQTWriterLegacy
            s, good, err = PDBQTWriterLegacy.write_string(setups[0])
        except ImportError:
            s, good = MoleculePreparation().write_pdbqt_string(), True
        if not good or "ATOM" not in s:
            print("  ❌ Meeko เขียน PDBQT ไม่สำเร็จ")
            return False
        n_atoms = sum(1 for ln in s.splitlines() if ln.startswith(("ATOM", "HETATM")))
        print(f"  ✅ Meeko เขียน PDBQT ได้  ({n_atoms} อะตอม)")
        return True
    except Exception as e:
        print(f"  ❌ {type(e).__name__}: {e}")
        return False


def main():
    print("=" * 68)
    print("ตรวจสภาพแวดล้อม — โครงงาน YSC sorafenib")
    print("=" * 68)
    print(f"Python  {sys.version.split()[0]}   ({platform.platform()})")
    print(f"env     {Path(sys.prefix).name}\n")

    ok, missing_req, missing_opt = check_packages()
    exe = check_vina()
    smoke = smoke_test()

    print("\n" + "=" * 68)
    if missing_req:
        print(f"❌ ขาดตัวที่จำเป็น: {', '.join(missing_req)}")
        print(f"   ลองลงใหม่:  pip install {' '.join(m.lower() for m in missing_req)}")
    if missing_opt:
        print(f"⚪ ยังไม่มี (ไม่ด่วน): {', '.join(missing_opt)}")
    if not missing_req and exe and smoke:
        print("✅ พร้อมใช้งานครบทุกอย่าง — ไปขั้นต่อไปได้เลย")
    elif not missing_req and smoke and not exe:
        print("⚠️  Python ครบแล้ว เหลือแค่วาง vina.exe")
    print("=" * 68)


if __name__ == "__main__":
    main()
