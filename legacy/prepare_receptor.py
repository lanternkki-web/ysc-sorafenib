#!/usr/bin/env python
"""
prepare_receptor.py — ทำความสะอาดโครงสร้างโปรตีนก่อนนำไป docking

ทำ 4 อย่าง:
  1. เหลือ chain เดียว  (สำคัญ — 1UWH มี 2 chain ถ้าไม่ตัดจะได้ช่องจับ 2 ช่อง)
  2. ลบน้ำและสารจากกระบวนการตกผลึก (GOL, EDO, SO4, DTT ฯลฯ)
  3. แยกลิแกนด์ที่ตกผลึกร่วมออกมาเก็บไว้ ใช้เป็นตัวเทียบตอน redocking
  4. เขียนโปรตีนล้วนออกมา พร้อมส่งต่อให้ PDB2PQR เติมไฮโดรเจน

ใช้:
    # ดูก่อนว่าในไฟล์มีอะไรบ้าง
    python prepare_receptor.py --pdb receptors/4asd.pdb --inspect

    # เตรียมจริง
    python prepare_receptor.py --pdb receptors/4asd.pdb --chain A --ligand BAX ^
        --name vegfr2_4asd ^
        --ligand-smiles "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"

ผลลัพธ์:
    receptors/<name>_clean.pdb   โปรตีนล้วน chain เดียว ไม่มีน้ำ
    refs/<name>_ligand.sdf       ลิแกนด์อ้างอิง (ถ้าให้ SMILES มาด้วยจะได้พันธะที่ถูกต้อง)
    refs/<name>_ligand.pdb       ลิแกนด์อ้างอิงแบบดิบ
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

# สารที่มาจากกระบวนการตกผลึก ไม่ใช่ยา — ตัดทิ้งเสมอ
CRYSTALLIZATION_JUNK = {
    "HOH", "WAT", "DOD",                      # น้ำ
    "SO4", "PO4", "NO3", "ACT", "FMT", "CIT", # ไอออนและกรด
    "GOL", "EDO", "PEG", "PG4", "MPD", "TRS", # สารป้องกันผลึกแตก
    "DTT", "BME", "MES", "EPE", "IMD",        # สารบัฟเฟอร์/รีดิวซ์
    "CL", "NA", "K", "BR", "IOD", "ACY",      # ไอออนอิสระ
}


def read_lines(pdb):
    with open(pdb, encoding="utf-8", errors="ignore") as fh:
        return fh.readlines()


def inspect(lines):
    chains_protein = Counter(l[21] for l in lines if l.startswith("ATOM"))
    het = Counter((l[17:20].strip(), l[21]) for l in lines if l.startswith("HETATM"))

    print("\nchain ของโปรตีน (ATOM)")
    print("-" * 56)
    for ch, n in sorted(chains_protein.items()):
        print(f"  chain {ch or '(ว่าง)'} : {n} อะตอม")

    print("\nโมเลกุลที่ไม่ใช่โปรตีน (HETATM)")
    print("-" * 56)
    for (res, ch), n in sorted(het.items(), key=lambda x: -x[1]):
        tag = "  <- ตัดทิ้ง" if res in CRYSTALLIZATION_JUNK else "  <- น่าจะเป็นลิแกนด์ ⭐"
        print(f"  {res:<5} chain {ch or '?':<2} : {n:>4} อะตอม{tag}")

    print("\nคำแนะนำ")
    print("-" * 56)
    if len(chains_protein) > 1:
        print(f"  ⚠ มี {len(chains_protein)} chain — ต้องเลือกมา 1 chain ด้วย --chain")
        print("    ปกติเลือก chain ที่มีลิแกนด์อยู่ และมีอะตอมครบที่สุด")
    else:
        ch = next(iter(chains_protein), "A")
        print(f"  ✅ มี chain เดียว ({ch}) ใช้ --chain {ch}")
    cands = {r for (r, _), _ in het.items() if r not in CRYSTALLIZATION_JUNK}
    if cands:
        print(f"  ลิแกนด์ที่เป็นไปได้: {', '.join(sorted(cands))}")
    print()


def extract(lines, chain, ligand):
    protein, lig, kept_het = [], [], set()
    for l in lines:
        if l.startswith("ATOM"):
            if l[21] == chain:
                protein.append(l)
        elif l.startswith("HETATM"):
            res = l[17:20].strip()
            if res == ligand and l[21] == chain:
                lig.append(l)
            elif res not in CRYSTALLIZATION_JUNK:
                kept_het.add(res)
        elif l.startswith(("TER", "END")):
            continue
    return protein, lig, kept_het


def ligand_to_sdf(pdb_path, sdf_path, smiles=None):
    """แปลงลิแกนด์เป็น SDF — ถ้าให้ SMILES มาด้วยจะกำหนดพันธะได้ถูกต้อง

    สำคัญ: ไฟล์ PDB ไม่เก็บข้อมูลชนิดพันธะ ถ้าไม่มี SMILES เป็นแม่แบบ
    RDKit ต้องเดาเอา ซึ่งมักผิดกับพันธะคู่และวงแหวนอะโรมาติก
    แล้วจะทำให้คำนวณ RMSD ผิดตามไปด้วย
    """
    mol = Chem.MolFromPDBFile(str(pdb_path), removeHs=False, sanitize=False)
    if mol is None:
        return None, "RDKit อ่านไฟล์ลิแกนด์ไม่ได้"

    if smiles:
        tpl = Chem.MolFromSmiles(smiles)
        if tpl is None:
            return None, "SMILES ที่ให้มาไม่ถูกต้อง"
        try:
            mol = AllChem.AssignBondOrdersFromTemplate(tpl, mol)
        except Exception as e:
            return None, (f"จับคู่กับ SMILES ไม่สำเร็จ ({e}) — "
                          f"ตรวจว่า SMILES ตรงกับลิแกนด์ในโครงสร้างจริงไหม")
    else:
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass

    w = Chem.SDWriter(str(sdf_path))
    w.write(mol)
    w.close()
    return mol, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--inspect", action="store_true", help="ดูอย่างเดียว ไม่เขียนไฟล์")
    ap.add_argument("--chain")
    ap.add_argument("--ligand", help="รหัส 3 ตัวอักษรของลิแกนด์ เช่น BAX")
    ap.add_argument("--name", help="ชื่อที่ใช้ตั้งไฟล์ผลลัพธ์ ควรตรงกับชื่อใน config.yaml")
    ap.add_argument("--ligand-smiles", help="SMILES ของลิแกนด์ (แนะนำอย่างยิ่ง)")
    ap.add_argument("--outdir", default="receptors")
    ap.add_argument("--refdir", default="refs")
    args = ap.parse_args()

    pdb = Path(args.pdb)
    if not pdb.exists():
        sys.exit(f"ไม่พบไฟล์: {pdb}")
    lines = read_lines(pdb)

    if args.inspect or not (args.chain and args.name):
        inspect(lines)
        if args.inspect:
            return
        sys.exit("ต้องระบุ --chain และ --name ด้วย (ดูคำแนะนำข้างบน)")

    protein, lig, kept_het = extract(lines, args.chain, args.ligand or "")

    if not protein:
        sys.exit(f"ไม่พบอะตอมโปรตีนใน chain {args.chain} — ตรวจชื่อ chain อีกครั้ง")

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    ref = Path(args.refdir); ref.mkdir(parents=True, exist_ok=True)

    clean = out / f"{args.name}_clean.pdb"
    with open(clean, "w", encoding="utf-8") as fh:
        fh.writelines(protein)
        fh.write("TER\nEND\n")

    print(f"\n{'=' * 56}")
    print(f"ที่มา      : {pdb}")
    print(f"chain      : {args.chain}")
    print(f"โปรตีน     : {len(protein)} อะตอม -> {clean}")

    if kept_het:
        print(f"\n⚠ มี HETATM ที่ไม่รู้จักและถูกตัดทิ้ง: {', '.join(sorted(kept_het))}")
        print("  ถ้าอันไหนเป็นโคแฟกเตอร์ที่จำเป็น (เช่น ไอออนโลหะในช่องจับ)")
        print("  ต้องเติมกลับเข้าไปเอง")

    if args.ligand:
        if not lig:
            print(f"\n❌ ไม่พบลิแกนด์ {args.ligand} ใน chain {args.chain}")
            print("   รันด้วย --inspect เพื่อดูว่ามีอะไรอยู่บ้าง")
        else:
            lig_pdb = ref / f"{args.name}_ligand.pdb"
            with open(lig_pdb, "w", encoding="utf-8") as fh:
                fh.writelines(lig)
                fh.write("END\n")
            heavy = sum(1 for l in lig if l[76:78].strip().upper() != "H")
            print(f"ลิแกนด์    : {len(lig)} อะตอม ({heavy} อะตอมหนัก) -> {lig_pdb}")

            sdf = ref / f"{args.name}_ligand.sdf"
            mol, err = ligand_to_sdf(lig_pdb, sdf, args.ligand_smiles)
            if err:
                print(f"  ⚠ แปลงเป็น SDF ไม่สมบูรณ์: {err}")
            else:
                note = "พันธะถูกต้องจาก SMILES" if args.ligand_smiles else "พันธะเดาจากพิกัด (ไม่แนะนำ)"
                print(f"             -> {sdf}  ({note})")

    print(f"{'=' * 56}")
    print("\nขั้นต่อไป — เติมไฮโดรเจนที่ pH 7.4:\n")
    print(f"  pdb2pqr30 --ff=AMBER --with-ph=7.4 \\")
    print(f"      --pdb-output={out}/{args.name}_h.pdb \\")
    print(f"      {clean} {out}/{args.name}.pqr\n")


if __name__ == "__main__":
    main()
