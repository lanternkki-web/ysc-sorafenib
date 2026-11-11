#!/usr/bin/env python
"""
make_box.py — คำนวณ docking box จากลิแกนด์ที่ตกผลึกร่วม

box ที่ผิดทำให้ผลทั้งโครงงานใช้ไม่ได้ ดังนั้นคำนวณจากลิแกนด์อ้างอิงเสมอ
อย่ากะด้วยตา

ใช้:
    # จากไฟล์ PDB ของโปรตีน โดยระบุชื่อ residue ของลิแกนด์
    python make_box.py --pdb receptors/4asd.pdb --resname BAX

    # หรือจากไฟล์ลิแกนด์ที่แยกออกมาแล้ว
    python make_box.py --ligand refs/4asd_ligand.sdf

ผลลัพธ์พิมพ์ออกมาในรูปแบบที่ก๊อปวางลง config.yaml ได้เลย
"""

import argparse
import math
import sys


def coords_from_pdb(pdb_path, resname):
    xyz = []
    resname = resname.strip().upper()
    with open(pdb_path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("HETATM"):
                continue
            if line[17:20].strip().upper() != resname:
                continue
            if line[76:78].strip().upper() == "H":   # ข้ามไฮโดรเจน
                continue
            xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return xyz


def coords_from_ligand(path):
    from rdkit import Chem
    p = str(path).lower()
    if p.endswith(".sdf") or p.endswith(".mol"):
        mol = next(iter(Chem.SDMolSupplier(str(path), removeHs=True)), None)
    elif p.endswith(".mol2"):
        mol = Chem.MolFromMol2File(str(path), removeHs=True)
    elif p.endswith(".pdb"):
        mol = Chem.MolFromPDBFile(str(path), removeHs=True)
    else:
        sys.exit("รองรับ .sdf .mol .mol2 .pdb เท่านั้น")
    if mol is None:
        sys.exit(f"อ่านลิแกนด์ไม่ได้: {path}")
    conf = mol.GetConformer()
    return [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z)
            for i in range(mol.GetNumAtoms())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb")
    ap.add_argument("--resname", help="ชื่อ residue ของลิแกนด์ใน PDB เช่น BAX")
    ap.add_argument("--ligand")
    ap.add_argument("--padding", type=float, default=8.0,
                    help="ระยะเผื่อรอบลิแกนด์ทุกแกน (Å) ค่ามาตรฐาน 8")
    ap.add_argument("--min-size", type=float, default=20.0)
    ap.add_argument("--max-size", type=float, default=30.0)
    args = ap.parse_args()

    if args.ligand:
        xyz = coords_from_ligand(args.ligand)
        src = args.ligand
    elif args.pdb and args.resname:
        xyz = coords_from_pdb(args.pdb, args.resname)
        src = f"{args.pdb} (resname {args.resname})"
    else:
        sys.exit("ต้องระบุ --ligand หรือ (--pdb และ --resname)")

    if not xyz:
        sys.exit("ไม่พบอะตอมของลิแกนด์ -- ตรวจชื่อ resname อีกครั้ง")

    xs, ys, zs = zip(*xyz)
    center = [(min(a) + max(a)) / 2 for a in (xs, ys, zs)]
    extent = [max(a) - min(a) for a in (xs, ys, zs)]
    size = [min(args.max_size, max(args.min_size, math.ceil(e + 2 * args.padding)))
            for e in extent]

    print(f"\nที่มา        : {src}")
    print(f"จำนวนอะตอม  : {len(xyz)}")
    print(f"ขนาดลิแกนด์  : {extent[0]:.1f} x {extent[1]:.1f} x {extent[2]:.1f} Å")
    print(f"เผื่อขอบ     : {args.padding} Å ต่อด้าน")
    if any(math.ceil(e + 2 * args.padding) > args.max_size for e in extent):
        print(f"⚠  มีแกนที่ถูกตัดลงเหลือ {args.max_size} Å -- box ใหญ่เกินไปจะทำให้ช้าและผลกระจาย")
    print("\nก๊อปบรรทัดนี้ลง config.yaml:\n")
    print(f"    center: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]")
    print(f"    size:   [{size[0]:.0f}, {size[1]:.0f}, {size[2]:.0f}]\n")


if __name__ == "__main__":
    main()
