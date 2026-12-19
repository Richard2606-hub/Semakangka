"""Command-line interface for SemakAngka fact-checking, benchmark building, and experiments."""

from __future__ import annotations

import argparse
import json
import sys

from semakangka.agent.statcheck_pot import StatCheckPoTAgent
from semakangka.data.benchmark_builder import build_benchmark
from semakangka.data.catalogue_builder import build_catalogue
from semakangka.eval.runner import run_all_experiments
from semakangka.export.notebook_exporter import save_notebook_file
from semakangka.training.distillation import export_verified_trajectories


def main() -> None:
    parser = argparse.ArgumentParser(prog="semakangka", description="SemakAngka Numeric Claim Verification CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="Build official data catalogue and bilingual benchmark")

    p_check = sub.add_parser("verify", help="Verify a numerical news claim with StatCheck-PoT")
    p_check.add_argument("claim", help="Claim text in English or Bahasa Melayu")
    p_check.add_argument("--export-notebook", action="store_true", help="Save runnable .ipynb notebook")

    sub.add_parser("experiments", help="Run full Experiments E1-E6 and print scorecard")
    sub.add_parser("distill-export", help="Export execution-verified QLoRA distillation trajectories")

    args = parser.parse_args()

    if args.cmd == "init":
        t = build_catalogue()
        c = build_benchmark()
        print(f"Built {len(t)} official tables and {len(c)} bilingual benchmark claims.")
    elif args.cmd == "verify":
        agent = StatCheckPoTAgent()
        res = agent.verify(args.claim)
        print(f"Verdict: {res.verdict.upper()} ({res.confidence * 100:.1f}% confidence)")
        print(f"Claimed: {res.claimed_value} {res.frame.unit} | Official: {res.recovered_value} {res.recovered_unit}")
        print(f"Trap: {res.detected_trap} | Dual Agreement: {res.dual_agreement}")
        print(f"Table: {res.selected_table.table_id if res.selected_table else 'None'}")
        print(f"Explanation: {res.explanation}")
        if args.export_notebook:
            nb_path = save_notebook_file(res)
            print(f"Saved runnable notebook: {nb_path}")
    elif args.cmd == "experiments":
        build_catalogue()
        build_benchmark()
        rep = run_all_experiments()
        print("=== E1: Baselines vs StatCheck-PoT ===")
        for s in rep["e1_systems"]:
            print(
                f"{s['system_label']:24s} | F1={s['macro_f1']:5.1f} | Acc={s['accuracy']:5.1f} "
                f"| Num={s['exact_number_recovery']:5.1f} | R@1={s['recall_at_1']:5.1f} "
                f"| ECE={s['ece']:.4f} | Brier={s['brier']:.4f}"
            )
        print("\n=== E2: Oracle Substitution ===")
        for st in rep["e2_oracle"]["stages"]:
            print(f"{st['stage']:32s} | F1={st['macro_f1']:5.1f} | Acc={st['accuracy']:5.1f} | Err={st['error_rate']:5.1f}%")
        print("\n=== E5: Ablations ===")
        for ab in rep["e5_ablations"]:
            print(f"{ab['system_label']:26s} | F1={ab['macro_f1']:5.1f} | Acc={ab['accuracy']:5.1f} | ECE={ab['ece']:.4f}")
        print("\n=== Hypothesis Scorecard (H1-H6) ===")
        for h in rep["hypotheses"]:
            tag = "PASS" if h["supported"] else "FAIL"
            print(f"  {h['id']} [{tag}]: {h['observed']}")
        print(f"\nInter-annotator Cohen's kappa: {rep['benchmark_summary']['inter_annotator']['cohens_kappa']}")
        print(f"Friedman test: chi2={rep['statistics']['friedman']['statistic']}, p={rep['statistics']['friedman']['p_value']}")
    elif args.cmd == "distill-export":
        info = export_verified_trajectories()
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
