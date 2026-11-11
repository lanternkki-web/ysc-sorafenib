#!/usr/bin/env python
"""
prepare_ligands.py — SMILES -> 3D -> PDBQT (RDKit + Meeko)

หมายเหตุสำคัญ: Meeko ไม่คำนวณพิกัด 3D และไม่กำหนด protonation state ให้
ดังนั้นลำดับที่ถูกต้องคือ
    standardize + tautomer (RDKit)  ->  protonation ที่ pH 7.4 (Dimorphite-DL)
    ->  embed 3D + optimize (RDKit) ->  PDBQT (Meeko)
สคริปต์นี้ทำตั้งแต่ขั้น embed เป็นต้นไป
ส่วน standardize/protonation ให้ทำบน iPad แล้วส่ง SMILES ที่ผ่านแล้วเข้ามา

ใช้:
    python prepare_ligands.py --in ligands/library_protonated.csv \
                              --outdir ligands/pdbqt \
                              --manifest ligands/manifest.csv

input CSV ต้องมีคอลัมน์:  ligand_id, smiles
"""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


def write_pdbqt(mol):
    """รองรับทั้ง Meeko API เก่าและใหม่"""
    from meeko import MoleculePreparation
    prep = MoleculePreparation()
    setups = prep.prepare(mol)

    # Meeko >= 0.5
    try:
        from meeko import PDBQTWriterLegacy
        for setup in setups:
            s, ok, err = PDBQTWriterLegacy.write_string(setup)
            if ok:
                return s
        raise RuntimeError(f"Meeko เขียน PDBQT ไม่สำเร็จ: {err}")
    except ImportError:
        pass

    # Meeko <= 0.4
    return prep.write_pdbqt_string()


def prepare_one(task):
    lig_id, smiles, outdir, seed, n_tries = task
    out_path = Path(outdir) / f"{lig_id}.pdbqt"

    if out_path.exists() and out_path.stat().st_size > 0:
        return (lig_id, "skipped", str(out_path), "")

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return (lig_id, "fail", "", "parse SMILES ไม่ได้")

        mol = Chem.AddHs(mol)

        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.useSmallRingTorsions = True
        cid = AllChem.EmbedMolecule(mol, params)

        if cid < 0:  # ลองใหม่แบบผ่อนเงื่อนไข
            params.useRandomCoords = True
            for extra in range(n_tries):
                params.randomSeed = seed + extra + 1
                cid = AllChem.EmbedMolecule(mol, params)
                if cid >= 0:
                    break
        if cid < 0:
            return (lig_id, "fail", "", "embed 3D ไม่สำเร็จ")

        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
            ff = "MMFF94"
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=1000)
            ff = "UFF"

        pdbqt = write_pdbqt(mol)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".pdbqt.tmp")
        tmp.write_text(pdbqt, encoding="utf-8")
        os.replace(tmp, out_path)          # atomic -> ไฟล์ครึ่งๆ กลางๆ จะไม่เกิด
        return (lig_id, "ok", str(out_path), ff)

    except Exception as e:
        return (lig_id, "fail", "", f"{type(e).__name__}: {e}"[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embed-retries", type=int, default=3)
    args = ap.parse_args()

    with open(args.infile, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "ligand_id" not in rows[0] or "smiles" not in rows[0]:
        sys.exit("input CSV ต้องมีคอลัมน์ ligand_id และ smiles")

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    tasks = [(r["ligand_id"], r["smiles"], args.outdir, args.seed, args.embed_retries)
             for r in rows]

    manifest_path = Path(args.manifest or Path(args.outdir).parent / "manifest.csv")
    new = not manifest_path.exists() or manifest_path.stat().st_size == 0
    mf = open(manifest_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(mf)
    if new:
        writer.writerow(["ligand_id", "status", "pdbqt", "detail", "smiles"])

    smiles_by_id = {r["ligand_id"]: r["smiles"] for r in rows}
    counts = {"ok": 0, "skipped": 0, "fail": 0}

    print(f"เตรียม {len(tasks)} โมเลกุล ด้วย {args.workers} process")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(prepare_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            lig_id, status, path, detail = fut.result()
            counts[status] += 1
            writer.writerow([lig_id, status, path, detail, smiles_by_id.get(lig_id, "")])
            if i % 200 == 0:
                mf.flush()
                print(f"  {i}/{len(tasks)}  ok={counts['ok']} "
                      f"skip={counts['skipped']} fail={counts['fail']}")
    mf.close()

    print(f"\nเสร็จ: ok={counts['ok']} skipped={counts['skipped']} fail={counts['fail']}")
    print(f"manifest: {manifest_path}")
    if counts["fail"]:
        print("** บันทึกจำนวนที่ล้มเหลวลงรายงานด้วย (เป็นส่วนหนึ่งของ attrition table) **")


if __name__ == "__main__":
    main()
