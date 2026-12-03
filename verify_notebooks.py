"""Validate executed notebooks, report links and public figure files."""
import json
from pathlib import Path
import re

import nbformat
from PIL import Image, ImageDraw, ImageOps

root=Path(__file__).resolve().parent
logs=root/"outputs/logs"
nbs=sorted((root/"notebooks").glob("*.ipynb"))
assert len(nbs)==13,len(nbs)
entries={}
for line in (logs/"notebook_execution.jsonl").read_text(encoding="utf-8").splitlines():
    rec=json.loads(line); entries[rec["notebook"]]=rec
for n in nbs:
    nb=nbformat.read(n,as_version=4);nbformat.validate(nb)
    assert entries[n.name]["status"]=="executed" and "Env1" in entries[n.name]["python"],n
    for cell in nb.cells:
        if cell.cell_type=="code":
            assert cell.execution_count is not None and all(o.output_type!="error" for o in cell.outputs),n
for md in [root/"README.md",root/"outputs/reports/FINAL_REPORT.md"]:
    for link in re.findall(r"\]\(([^)]+)\)",md.read_text(encoding="utf-8")):
        if "://" not in link: assert (md.parent/link).is_file(),(md,link)
fig=root/"outputs/figures"
plots=sorted(fig.rglob("*.png"))
for off in range(0,len(plots),12):
    sample=plots[off:off+12]
    sheet=Image.new("RGB",(1380,((len(sample)+2)//3)*310),"#e8eef1")
    d=ImageDraw.Draw(sheet)
    for j,path in enumerate(sample):
        with Image.open(path) as original: original.verify()
        assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
        with Image.open(path) as original: thumb=ImageOps.contain(original.convert("RGB"),(442,283))
        x,y=(j%3)*460,(j//3)*310
        sheet.paste(thumb,(x+(460-thumb.width)//2,y+19))
        d.text((x+6,y+3),str(path.relative_to(fig)),fill="#223543")
    sheet.save(logs/f"figure_review_{off//12+1}.png")
print(f"Validated {len(nbs)} executed notebooks, {len(plots)} PNG/PDF pairs and all local Markdown links.")
