"""Append a dated entry to one object's note in HST-Paper/Data/decisions.csv, and optionally set its grade.

    python ledger_append.py INDEX --text "GTR 2026-12-08: ..." [--manmask 3] [--reason "a;b"] [--dry-run]

The ledger is append-only history: the text is added to the END of the row's
note and nothing already there is altered, except that a note opening with
"CURRENT GRADE: manmask N." has that sentence brought up to date when the grade
changes.  The file is edited as bytes so that no other row changes (it has
CRLF line ends and embedded quotes that a csv round trip does not preserve);
the script then re-reads the file with the csv module and refuses to write
unless exactly that one row differs.
"""
import argparse, csv, io, re, sys, time

LEDGER = "/Users/gtr/Work/git/HST-Paper/Data/decisions.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=int); ap.add_argument("--text", required=True)
    ap.add_argument("--manmask", type=int, default=None); ap.add_argument("--reason", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    csv.field_size_limit(10 ** 9)
    raw = open(LEDGER, "rb").read()
    m = re.search(rb'\n(%03d_[^,]*),(\d),([^,]*),"' % a.index, raw)
    if not m:
        sys.exit("no row for index %03d" % a.index)
    j = m.end()
    while True:                                   # the closing quote of the note: a lone '"' before the line end
        j = raw.index(b'"\r\n', j)
        if raw[j - 1:j] != b'"' or raw[j - 2:j] == b'""':
            break
        j += 1
    body, old = raw[m.end():j], int(m.group(2))
    grade = old if a.manmask is None else a.manmask
    reason = m.group(3) if a.reason is None else a.reason.encode()
    if grade != old:
        h = re.match(rb"CURRENT GRADE: manmask \d[^.]*\.", body)
        if h:
            body = (b"CURRENT GRADE: manmask %d (set %s; see the last entries of this note; it was %d until then)."
                    % (grade, time.strftime("%Y-%m-%d").encode(), old)) + body[h.end():]
    text = a.text.strip().replace('"', '""').encode()
    new = raw[:m.start() + 1] + m.group(1) + b",%d," % grade + reason + b',"' + body + b" " + text + raw[j:]
    x = list(csv.reader(io.StringIO(raw.decode(), newline=""))); y = list(csv.reader(io.StringIO(new.decode(), newline="")))
    ch = [(p[0], p[1], q[1], p[2], q[2]) for p, q in zip(x, y) if p != q]
    if len(x) != len(y) or len(ch) != 1:
        sys.exit("refusing to write: %d rows would change" % len(ch))
    print("%s: manmask %s -> %s, reason %r -> %r, note +%d characters" % (ch[0][0], ch[0][1], ch[0][2], ch[0][3], ch[0][4], len(text) + 1))
    if not a.dry_run:
        open(LEDGER, "wb").write(new)


if __name__ == "__main__":
    main()
