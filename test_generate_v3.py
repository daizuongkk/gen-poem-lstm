"""Sinh thơ thử nghiệm với checkpoint đã huấn luyện (không train lại).

Đặt file trong thư mục gốc LucBat-LSTM-V3, kích hoạt môi trường Python của dự án.
Ví dụ:
    python test_generate_v3.py --run runs/gpu_v3_01/hierarchical --device cuda
    python test_generate_v3.py --cases siblings home --seeds 42 101 2026
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

# Tập ví dụ bổ sung để kiểm tra định tính (không phải tập benchmark đã khóa).
CASES: dict[str, dict[str, Any]] = {
    "siblings": dict(theme="anh chị em cùng vượt qua khó khăn, giúp đỡ nhau",
                     topic="gia đình", subtopic="gia đình/anh chị em",
                     keywords=["anh em", "ruột thịt", "đùm bọc"], lines=4),
    "parents": dict(theme="nhớ công cha nghĩa mẹ, mong đền đáp khi trưởng thành",
                    topic="gia đình", subtopic="gia đình/cha mẹ",
                    keywords=["công cha", "nghĩa mẹ", "hiếu thảo"], prefix="mẹ hiền", lines=8),
    "home": dict(theme="người đi học xa nhớ đồng quê và con đò tuổi thơ",
                 topic="quê hương", subtopic="quê hương/nhớ quê",
                 keywords=["đồng quê", "bến đò", "quê nhà"], prefix="quê nhà", lines=6),
    "spring": dict(theme="sắc hoa mùa xuân đem niềm vui và hy vọng cho mọi người",
                   topic="thiên nhiên", subtopic="thiên nhiên/mùa xuân",
                   keywords=["hoa nở", "gió xuân", "chim én"], prefix="mùa xuân", lines=4),
    "love": dict(theme="hai người yêu nhau ở xa, vẫn thủy chung chờ ngày đoàn tụ",
                 topic="tình yêu", subtopic="tình yêu/xa cách",
                 keywords=["người thương", "chờ mong", "tương tư"], lines=8),
    "friendship": dict(theme="người bạn thân luôn động viên khi gặp thất bại",
                       topic="tình bạn", subtopic="tình bạn/tri kỷ",
                       keywords=["bạn hiền", "tri kỷ", "bạn bè"], lines=6),
    "work": dict(theme="người nông dân chăm chỉ làm ruộng mong mùa màng tốt tươi",
                 topic="cuộc sống", subtopic="cuộc sống/lao động",
                 keywords=["ruộng đồng", "làm ruộng", "cơm áo"], lines=8),
    "homeland": dict(theme="yêu non sông, giữ gìn quê hương cho thế hệ mai sau",
                     topic="đất nước", subtopic="đất nước/non sông",
                     keywords=["non sông", "nước nhà", "tổ quốc"], prefix="non sông", lines=4),
    "auto_route": dict(theme="lòng biết ơn cha mẹ và công lao của mẹ hiền",
                       keywords=["cha mẹ", "mẹ hiền"], lines=4),
    "long_poem": dict(theme="kỷ niệm mái nhà tuổi thơ và niềm mong nhớ khi xa quê",
                       topic="quê hương", subtopic="quê hương/nhớ quê",
                       keywords=["quê hương", "mái nhà", "nhớ quê"], lines=12),
}
METRICS = ("topic", "coherence", "plan", "coverage", "repeat", "raw_lm_mean_logp")
CSV_METRICS = {key: "topic_score" if key == "topic" else key for key in METRICS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/gpu_v3_01/hierarchical")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    parser.add_argument("--backend", default="embedding", choices=["embedding", "lexical"])
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--out", type=Path, default=None, help="Thư mục mới để lưu kết quả")
    parser.add_argument("--list", action="store_true", help="Liệt kê kịch bản, không tải model")
    args = parser.parse_args()
    if not 1 <= args.samples <= 256:
        parser.error("--samples phải từ 1 đến 256")
    if args.width < 1:
        parser.error("--width phải >= 1")
    return args


def write_results(out: Path, records: list[dict[str, Any]]) -> None:
    (out / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["case", "seed", "theme", "topic", "subtopic", "requested_lines", "prefix", "strict",
              "prefix_ok", "route_ok", "score", *CSV_METRICS.values(), "warnings", "error", "poem"]
    # UTF-8 BOM giúp Excel trên Windows nhận tiếng Việt.
    with (out / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in records:
            result = row.get("result") or {}
            checks = row.get("checks") or {}
            components = result.get("components") or {}
            args = row["request"]
            writer.writerow(dict(case=row["case"], seed=row["seed"], theme=args["theme"],
                                 topic=result.get("topic", args.get("topic", "")),
                                 subtopic=result.get("subtopic", args.get("subtopic", "")),
                                 requested_lines=args["lines"], prefix=args.get("prefix", ""),
                                 strict=checks.get("strict", False), prefix_ok=checks.get("prefix_ok", ""),
                                 route_ok=checks.get("route_ok", ""), score=result.get("score", ""),
                                 **{name: components.get(key, "") for key, name in CSV_METRICS.items()},
                                 warnings=" | ".join(result.get("warnings") or []),
                                 error=row.get("error", ""), poem=result.get("text", "")))


def run_suite(args: argparse.Namespace) -> int:
    run = Path(args.run)
    for filename in ("best.pt", "metadata.json"):
        if not (run / filename).is_file():
            print(f"Không tìm thấy {run / filename}. Hãy sửa --run.", file=sys.stderr)
            return 2
    # Import sau khi kiểm tra args: --help và --list không cần PyTorch.
    from lucbat_v3.generate import generate
    from lucbat_v2.poetics import form_metrics, tokenize

    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    print("Model:", metadata.get("model_type", "unknown"))
    out = args.out or Path("runs/manual_tests") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, Any]] = []
    (out / "config.json").write_text(json.dumps({
        "run": str(run.resolve()), "model_type": metadata.get("model_type"),
        "device": args.device, "backend": args.backend, "local_only": args.local_only,
        "width": args.width, "samples": args.samples,
        "cases": args.cases, "seeds": args.seeds,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    for case_id in args.cases:
        request = CASES[case_id].copy()
        for seed in args.seeds:
            record: dict[str, Any] = {"case": case_id, "seed": seed, "request": request}
            print(f"\n{'=' * 68}\n{case_id} | seed={seed} | {request['lines']} dòng")
            try:
                if case_id == "auto_route":
                    expected_parent, expected_sub = "gia đình", "gia đình/cha mẹ"
                else:
                    expected_parent, expected_sub = request["topic"], request["subtopic"]
                result = generate(run=run, **request, device=args.device, backend=args.backend,
                                  local_only=args.local_only, seed=seed,
                                  samples=args.samples, width=args.width)
                lines = result["lines"]
                prefix = tokenize(request.get("prefix", ""))
                form = form_metrics(lines, request["lines"])
                checks = {
                    "strict": form["strict"]["passed"] == 1,
                    "prefix_ok": bool(lines and list(lines[0][:len(prefix)]) == prefix),
                    "route_ok": (result["topic"], result["subtopic"]) == (expected_parent, expected_sub),
                }
                record.update(result=result, checks=checks)
                print(result["text"])
                print("Topic/subtopic:", result["topic"], "/", result["subtopic"])
                print("Form:", form)
                print("Checks:", checks)
                print("Score:", result["score"], "| Components:", result["components"])
                print("Warnings:", result["warnings"])
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                print("ERROR:", record["error"], file=sys.stderr)
            records.append(record)
            # Ghi cả kết quả lỗi, cập nhật sau mỗi lần sinh để tránh mất toàn bộ khi dừng.
            write_results(out, records)

    successful = [r for r in records if r.get("result")]
    passed = sum(all(r.get("checks", {}).get(k, False)
                     for k in ("strict", "prefix_ok", "route_ok")) for r in records)
    summary = {
        "total": len(records), "generated": len(successful), "checks_passed": passed,
        "strict_passed": sum(r.get("checks", {}).get("strict", False) for r in records),
        "generation_errors": len(records) - len(successful),
        "metric_means_on_generated": {
            k: mean(values) for k in METRICS
            if (values := [r["result"]["components"][k] for r in successful
                           if k in r["result"]["components"]])
        },
        "note": "Điểm tự động chỉ là proxy, không phải đánh giá ngữ nghĩa của người đọc.",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n", json.dumps(summary, ensure_ascii=False, indent=2))
    print("Kết quả:", out.resolve())
    return 0 if passed == len(records) else 1


if __name__ == "__main__":
    args = parse_args()
    if args.list:
        for name, request in CASES.items():
            print(f"{name:12} {request['lines']:>2} dòng | {request['theme']}")
        raise SystemExit(0)
    raise SystemExit(run_suite(args))
