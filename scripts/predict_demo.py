"""Print the top-3 calibrated predictions for both orders of a SMILES pair.

Usage: python scripts/predict_demo.py "SMILES_A" "SMILES_B" [--checkpoint {eval,demo}]

demo (default) was trained on all pairs; use eval for anything that is evaluated.
"""

import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from rdkit import RDLogger  # noqa: E402

from src.interfaces.predictor import fill_template  # noqa: E402
from src.verify.evidence import load_predictor  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("smiles_a")
    ap.add_argument("smiles_b")
    ap.add_argument("--checkpoint", choices=["eval", "demo"], default="demo")
    ap.add_argument("--name-a", default="Drug A")
    ap.add_argument("--name-b", default="Drug B")
    args = ap.parse_args()

    ckpt = repo_root / "checkpoints" / f"gnn_siamese_{args.checkpoint}"
    try:
        predictor = load_predictor(args.checkpoint)
    except FileNotFoundError as e:
        sys.exit(f"error: {e}")
    pred = predictor.predict_pair(args.smiles_a, args.smiles_b, top_k=3)
    print(f"checkpoint={args.checkpoint} ({ckpt.relative_to(repo_root).as_posix()})")
    print(f"model={pred.model_name} version={pred.model_version} confidence={pred.confidence:.3f}")
    for title, rows, d1, d2 in (
        (f"{args.name_a} as Drug1", pred.a_as_drug1, args.name_a, args.name_b),
        (f"{args.name_b} as Drug1", pred.b_as_drug1, args.name_b, args.name_a),
    ):
        print(f"\n{title}:")
        for r in rows:
            sym = " [symmetric]" if r.is_symmetric else ""
            print(f"  {r.probability:.3f}  class {r.label_id:2d}{sym}: {fill_template(r.template_text, d1, d2)}")
    print("\nModel output from a benchmark snapshot; not clinical advice. It never implies a combination is safe.")


if __name__ == "__main__":
    main()
