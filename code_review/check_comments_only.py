"""Prove that edits to Python files changed only comments and docstrings.

Each file is parsed twice -- as it is in the working tree and as it was at a
git commit (default HEAD) -- into Python's abstract syntax tree (AST).  The AST
is what the interpreter executes; comments never enter it, and docstrings
enter only as string constants, which are removed here before comparing.  If
the two trees are identical, the edit cannot have changed what the code does.

One caveat, by design: a docstring is still visible to code that reads
``__doc__`` (for example ``argparse.ArgumentParser(description=__doc__)``), so
an edited module docstring can change a script's --help text.  It cannot
change any computed number.

Usage, from the repository root:
    python code_review/check_comments_only.py FILE [FILE ...]            # vs HEAD
    python code_review/check_comments_only.py --rev 745f6fe FILE ...     # vs a commit
    python code_review/check_comments_only.py --root /some/copy FILE ... # edited copies
           (FILE is still the repository path; the edited text is read from
            /some/copy/FILE instead of the working tree)
Exit status 0 if every file is unchanged in code, 1 otherwise.
"""
import argparse
import ast
import os
import subprocess
import sys


def strip_docstrings(tree):
    """Remove the docstring (a leading string-constant statement) from the
    module and from every class and function body, in place."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:]
    return tree


def code_only(source):
    """The AST of `source` with docstrings removed, as a string.
    include_attributes=False drops line and column numbers, so code that has
    merely moved down the file (because comments were added above it)
    compares equal."""
    return ast.dump(strip_docstrings(ast.parse(source)), include_attributes=False)


def main():
    ap = argparse.ArgumentParser(description="Check that edits changed only comments and docstrings.")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--rev", default="HEAD", help="git commit to compare against (default HEAD)")
    ap.add_argument("--root", default=".", help="read the edited files from this directory (default: the working tree)")
    a = ap.parse_args()
    bad = 0
    for f in a.files:
        old = subprocess.run(["git", "show", "%s:%s" % (a.rev, f)], capture_output=True, text=True)
        if old.returncode != 0:
            print("NEW?      %s (not in %s)" % (f, a.rev)); bad += 1; continue
        same = code_only(old.stdout) == code_only(open(os.path.join(a.root, f)).read())
        print("%-9s %s" % ("same code" if same else "CHANGED", f))
        bad += not same
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
