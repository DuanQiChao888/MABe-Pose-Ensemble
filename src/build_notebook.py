"""Generate an offline Kaggle notebook. Parameters remain a separate input file."""

import ast
import hashlib
from pathlib import Path

import nbformat as nb

SOURCE = Path(__file__).resolve().parent


def module_code(name):
    """Inline the shared inference modules without their CLI or project imports."""
    source = (SOURCE / f"{name}.py").read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    for node in ast.parse(source).body:
        if name == "mabe_metric" and isinstance(node, ast.FunctionDef) and node.name == "evaluate_details":
            lines = lines[: node.lineno - 1]
            break
        if name == "inference":
            if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
                lines = lines[: node.lineno - 1]
                break
            if isinstance(node, ast.ImportFrom) and node.module in {
                "features",
                "model",
                "decode",
                "mabe_metric",
            }:
                lines[node.lineno - 1 : node.end_lineno] = [""] * (node.end_lineno - node.lineno + 1)
    return "".join(lines).strip()


def code(source):
    compile(source, "<notebook>", "exec")
    return nb.v4.new_code_cell(source)


def notebook(bundle_path):
    digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    md = nb.v4.new_markdown_cell
    cells = [
        md(
            """# MABe 2025 · Temporal pose ensemble

Attach the MABe competition and your own `bundle.json` as Kaggle inputs.
The notebook runs offline on CPU. It reads the test metadata at runtime and writes
one row per detected event. The matching model bundle is required.

The ensemble averages four folds of a temporal convolutional network and four
folds of a second network with a bidirectional GRU. Each input stream represents
a single mouse or an ordered pair, sampled at 15 Hz. Thresholds are calibrated
by lab and action using out-of-fold predictions.

Data by Jennifer J. Sun et al., [MABe Challenge — Social Action Recognition in Mice](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/data), Kaggle, 2025, CC BY 4.0.
Related method in the [second-place write-up](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/writeups/2nd-place-solution)."""
        ),
        md("## Pose normalization and features"),
        code(module_code("features")),
        md("## Temporal networks and interval decoding"),
        code(module_code("model")),
        code(module_code("decode")),
        md("## Validate event intervals"),
        code(module_code("mabe_metric")),
        md("## Load the numeric parameters"),
        code(
            """import hashlib

root = Path("/kaggle/input")
bundles = list(root.rglob("bundle.json"))
if len(bundles) != 1:
    raise ValueError(f"Expected one bundle.json input, got {bundles}")
payload = bundles[0].read_bytes()
if hashlib.sha256(payload).hexdigest() != "EXPECTED_DIGEST":
    raise ValueError("The bundle does not match this notebook")
spec = json.loads(payload)
if spec["mode"] != "ensemble" or len(spec["networks"]) != 8:
    raise ValueError("Expected both four-fold models")
del payload""".replace(
                "EXPECTED_DIGEST", digest
            )
        ),
        md("## Predict events across all available videos"),
        code(module_code("inference")),
        code(
            """choices = [f.parent for f in root.rglob("test.csv") if (f.parent / "test_tracking").is_dir()]
if len(choices) != 1:
    raise ValueError(f"Expected one competition input, got {choices}")
submission = submit(choices[0], spec, Path("/kaggle/working/submission.csv"))
print(submission.head())"""
        ),
    ]
    book = nb.v4.new_notebook(
        cells=cells,
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    )
    for idx, cell in enumerate(book.cells):
        cell.id = f"mabe-{idx:02d}"
    nb.validate(book)
    return book


def main():
    dest = Path("submissions")
    book = notebook(dest / "bundle.json")
    output = dest / "mabe.ipynb"
    nb.write(book, output)
    print(f"Notebook saved to {output}. Attach your matching bundle.json separately.")


if __name__ == "__main__":
    main()
