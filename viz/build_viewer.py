"""Inline demo.json into the viewer template -> one self-contained HTML."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
demo, out = Path(sys.argv[1]), Path(sys.argv[2])
html = (HERE / "viewer_template.html").read_text()
data = demo.read_text().replace("</", "<\\/")
out.write_text(html.replace("__DATA__", data))
print(out, out.stat().st_size // 1024, "KB")
