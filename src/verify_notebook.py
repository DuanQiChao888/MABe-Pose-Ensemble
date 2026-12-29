"""Compare the generated notebook's predictions with local sample inference."""

from pathlib import Path

import nbformat as nb

from build_notebook import notebook


def main():
    dest = Path("submissions")
    source = nb.read(dest / "mabe.ipynb", as_version=4)
    expected = notebook(dest / "bundle.json")
    if source != expected:
        raise ValueError("Notebook differs from local source. Rebuild with python src/build_notebook.py.")
    context = {"__name__": "__main__"}
    for cell in expected.cells:
        if cell.cell_type != "code":
            continue
        body = cell.source.replace('Path("/kaggle/input")', 'Path("data")')
        body = body.replace('list(root.rglob("bundle.json"))', '[Path("submissions/bundle.json")]')
        body = body.replace('Path("/kaggle/working/submission.csv")', 'Path("submissions/check.csv")')
        exec(compile(body, cell.id, "exec"), context)
    if (dest / "check.csv").read_bytes() != (dest / "submission.csv").read_bytes():
        raise ValueError("Notebook and local predictions differ")
    print("Verified byte-identical sample output from the generated notebook")


if __name__ == "__main__":
    main()
