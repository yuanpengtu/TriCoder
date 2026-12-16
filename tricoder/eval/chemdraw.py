"""ChemDraw (CoSyn-400K chemical validation-128): the paper's own metrics.

No official scorer exists. VinciCoder App. F prompts open models for
`smiles = <SMILES>` code drawn with RDKit or Indigo; Alg. 1 scores Tanimoto on
radius-2 Morgan fingerprints, invalid SMILES scoring 0. Exec is "chemically
valid code": the program renders in the sandbox chemistry runtime. The paper leaves
the parser, bit length and Exec rule open, so every variant is reported and the
released checkpoints decide which one reproduces Table 3 (paper-spec label).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

NAME = "chemdraw"
WORKER = Path(__file__).with_name("eval_worker.py")
# Verbatim from VinciCoder v3 Fig. 10 (including "RKiT").
PROMPT = (
    "Create a Python script that displays a visual representation of the "
    "molecule shown in the image. Utilize 'smiles = <SMILES> string' to define "
    "the smile and RKiT or Indigo for plot."
)
SAMPLING = {"max_tokens": 4096, "temperature": 0.0}
PARQUET = "CoSyn-400K/chemical/validation-00000-of-00001.parquet"
FENCE = re.compile(r"```(?:python|py)?[^\n]*\n(.*?)```", re.S)
SMILES = re.compile(r"""\bsmiles\s*=\s*[rRuU]?(['"])(.+?)\1""", re.I)


def cases(root: Path) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(root / PARQUET, columns=["id", "image", "code"])
    return [
        {"id": row["id"], "image": row["image"]["bytes"], "smiles": row["code"]}
        for row in table.to_pylist()
    ]


def prompt(case: dict) -> dict:
    return {"system": None, "text": PROMPT, "image": case["image"]}


def code_of(completion: str) -> str:
    blocks = FENCE.findall(completion)
    return blocks[0] if blocks else completion


def smiles_of(completion: str) -> str | None:
    match = SMILES.search(code_of(completion)) or SMILES.search(completion)
    return match.group(2).strip() if match else None


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    return [
        ("python", json.dumps({"mode": "python_exec", "code": code_of(completion)}))
    ]


def tanimoto(predicted: str | None, reference: str) -> float | None:
    """Alg. 1: 0 when either SMILES is invalid; None marks an invalid prediction.

    Two released references (Ionic_liquids_0-107, Organometallics_0-16) do not
    parse in RDKit 2025.09.1; Alg. 1 scores them 0 for every model.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    molecules = [
        Chem.MolFromSmiles(value) if value else None for value in (predicted, reference)
    ]
    if molecules[0] is None:
        return None
    if molecules[1] is None:
        return 0.0
    fingerprints = [
        AllChem.GetMorganFingerprintAsBitVect(molecule, 2, nBits=2048)
        for molecule in molecules
    ]
    return DataStructs.TanimotoSimilarity(*fingerprints)


def score(case: dict, completion: str, results: list) -> dict:
    image, report = results[0]
    predicted = smiles_of(completion)
    similarity = tanimoto(predicted, case["smiles"])
    return {
        "id": case["id"],
        "executed": bool(report and report.get("executed")),
        "drew_image": image is not None,
        "smiles": predicted,
        "smiles_valid": similarity is not None,
        "tanimoto": similarity or 0.0,
    }


def aggregate(rows: list[dict]) -> dict:
    count = len(rows)
    executed = [row for row in rows if row["executed"]]

    def mean(values):
        values = list(values)
        return 100 * sum(values) / len(values) if values else 0.0

    return {
        "rows": count,
        "exec_rate": mean(row["executed"] for row in rows),
        "smiles_valid_rate": mean(row["smiles_valid"] for row in rows),
        "exec_and_valid_rate": mean(
            row["executed"] and row["smiles_valid"] for row in rows
        ),
        # Primary: failures stay in the denominator at 0 (Alg. 1).
        "tanimoto": mean(row["tanimoto"] for row in rows),
        "tanimoto_executed_only": mean(row["tanimoto"] for row in executed),
    }
